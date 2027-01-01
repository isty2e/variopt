# Changelog

All notable changes to `variopt` are documented here.

This project follows the [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
format. Stability guarantees for the public surface are documented in the
`Stability Policy` reference page (`docs/reference/stability.md`).

## [Unreleased]

### Breaking

- For a custom run method, change `RunMethod[State, Proposal[T], Record]` to
  `RunMethod[State, T, Record]`. Keep returning `Proposal[T]` from `ask()` and
  use `EvaluationAttemptBatch[T, Record]` in `tell_attempts()`. The previous
  annotation let those methods disagree about the candidate type. Both forms
  use three type arguments, so a compatibility alias cannot distinguish them.
- Build `RunReport`, `RunResult` and `NondominatedRunSurface` from `successes=`
  (use `()` for an empty history). To import records, use
  `RunReport.from_records()`, `RunResult.from_observations()` or
  `NondominatedRunSurface.from_records()`. Attach refinements to the successes
  or pass them to the import factory. The constructors no longer take separate
  refinements, observations, records, winners or frontiers. To break a tie,
  use `RunResult(successes=history, best_index=i)`. A detached observation
  cannot identify which of two identical observations incurred a given cost,
  so there is no automatic conversion. An explicit total cost must be an
  integer at least as large as the sum of the success and failure costs.
- `CandidateRefinement` now requires `changed_leaf_paths`. Pass `()` to keep
  the previous default of no attributed paths, or `None` if the paths are
  unknown and CSA may infer them. An omitted argument could mean either, so
  callers must choose explicitly. If an evaluator changes the candidate,
  include the refinement even when the paths are unknown. A record's request
  must refer to the source or the evaluated point. Imports now reject a
  conflicting source before extracting the record's values. For a custom
  record, pass the issued proposal in the request: `RunReport` now checks
  that it can deliver all feedback records at construction time.
- `DifferentialEvolutionOptimizer` now reuses parent validation while building a
  generation. Custom spaces must leave the parents and their validity rules
  unchanged during proposal construction and must not rely on repeated calls
  to `validate`. Move such updates outside proposal construction. The space
  interface does not signal changes to validity rules; retaining the old
  behavior would require repeated checks for custom spaces. Built-in spaces
  require no changes.

### Fixed

- CSA, the generational GAs and differential evolution match successful
  evaluations to the original proposal by ID and search-space equality, even
  after refinement or a process round trip. When you call CSA's
  `tell_attempts()` directly, failures still consume pending proposals by ID alone.
- The first check of a protocol's record now uses the search space's
  candidate equality. Reusing a custom record no longer lets a changed
  request or candidate bypass validation when building feedback or results.
- Built-in local searches keep the selected evaluation's payload and report
  its refinement relative to the original proposal, even when the evaluator
  changed the first candidate and the search found no improvement. The cost
  still covers the whole episode.
- If SciPy returns a non-finite solution and the original point fails,
  `ScipyMinimizeKernel` returns the best successful probe and counts all
  evaluations. Previously it discarded successful probes and reported only
  the cost of failures, which could abort a request-local episode.
- Type checkers now accept typed children such as `ArraySpace[int, int]`
  and `CategoricalSpace[str]` in `TupleSpace` and `RecordSpace`.
- With `stop_at_checkpoint_boundary=True`, `Study.run()` and `Study.optimize()`
  no longer stop during a CSA reference-bank refresh. Previously they could
  return a state that `CSAOptimizer.state_to_dict()` rejected.
- `CSAOptimizer.from_space_defaults()` and `derive_csa_defaults()` now preserve
  permutations nested in records, tuples, and arrays. Both presets select
  each ordering as a unit. Editing positions independently could produce
  duplicate entries. The new grouped operators change configuration fingerprints
  for these schedules. Top-level permutation defaults are unchanged.
- `Study` checks the request count of async evaluator sessions before collecting
  results or returning a resumable step session. When validation rejects a
  session, it attempts to cancel it without hiding the original error if the
  evaluator's cleanup fails.
- `MixtureVariation` rejects non-finite weights at construction and never
  selects a zero-weight operator. It compares draws against exact cumulative
  weight ratios, including when the float sum would overflow or the weights
  are subnormal. Same-seed choices can differ where the old calculation rounded
  the threshold into a different interval. Built-in mixtures now use manifest
  component version 2, so a restore guard rejects their earlier fingerprints.
  Checkpoint payloads are unchanged. To replay a version-1 mixture exactly,
  use the original software environment.
- Built-in CSA variation operators reject `NaN` for fractions and
  recombination probabilities at construction.
- Stale-async runs with `count_evaluation_cost=False` count attempt slots at
  submission. Refills no longer exceed `max_evaluations` while earlier
  requests are still running. Reports continue to show logical evaluation cost.
- CSA samples covariance-guided mutations directly from the stabilized
  eigendecomposition, avoiding spurious positive-semidefiniteness warnings on
  ill-conditioned covariance matrices. Each sample uses the same stabilized
  covariance and number of standard normal draws, but same-seed trajectories
  can differ. Built-in proposal policies with covariance enabled now use
  manifest component version 2, so a restore guard rejects their earlier
  fingerprints. Continue an earlier run in its original software environment
  when exact replay matters. Checkpoint payloads are unchanged.
- When a built-in structured operator uses a different search space, CSA now
  checks parents against that space before applying the operator. Adaptive
  mutation also rejects children outside the optimizer's space before issuing
  them as proposals.
- With `count_evaluation_cost=False`, hard-failure reports and stale-async
  reports now carry the logical evaluation cost reported by attempts, as
  completed synchronous runs already did, instead of the completed attempt-slot
  count. The slot count fell below the reported cost whenever an attempt
  reported more than one evaluation, such as a local-search episode: a later
  hard failure then surfaced as the original exception without a partial
  report, and a stale-async run failed with `ValueError` while building its
  report. Reports are unchanged when every attempt costs one evaluation.
- `CSAOptimizer.state_from_dict()` no longer depends on the key order of
  serialized `RecordSpace` candidates when it uses the built-in candidate
  codec. A checkpoint written with reordered mapping keys, for example by
  `json.dumps(..., sort_keys=True)`, previously failed to restore with
  `ValueError` whenever a record's fields were not declared in that order.
  Field names and leaf value types are validated as before.
- Differential evolution now forms donors for log-scaled `RealSpace` and
  `IntegerSpace` leaves in log coordinates, as those spaces document, and
  clamps them at the coordinate bounds. Donors were previously computed from
  raw values, so a step depended on the magnitude of the parents instead of
  their ratio. Both `DifferentialEvolutionOptimizer` and CSA's
  `DifferentialEvolutionVariation` operator are affected. Same-seed runs change
  only for spaces with a log-scaled leaf; linear leaves keep their arithmetic
  and trajectories.
  The built-in component version that `CSAConfigurationManifest` records for
  `DifferentialEvolutionVariation` is now 2. Manifest fingerprints therefore
  change for every CSA configuration that uses this operator, including spaces
  without log-scaled leaves, and a restore guard that compares against a
  manifest recorded by an earlier release rejects the checkpoint.
- `DEProfile` and CSA's `DifferentialEvolutionVariation` now reject a
  `mutation_range` with an infinite or NaN bound with `ValueError`. Such a
  range was accepted; depending on the leaf type, the donor then was a bound
  value or integer rounding raised during the run.
- Components that change one leaf at a time now reject a `PermutationSpace`
  with more than one position, at the top level or nested in a record, tuple,
  or array, with `TypeError` before any evaluation. They previously accepted
  the space and failed during the run with `permutation candidate must not
  contain duplicate entries`. This applies to `DifferentialEvolutionOptimizer`
  and CSA's `DifferentialEvolutionVariation` at construction, and to the
  structured local-search kernels when they prepare a search. A kernel's
  `TypeError` reaches a `Study` caller as the cause of `RunExecutionFailed`,
  like its other space rejections. A batch whose proposals all disable local
  search still evaluates each original proposal once.

## [0.3.0] - 2026-09-29

### Breaking

- Numeric space constructors now reject unsupported bounds with `ValueError`.
  Nonconstant `RealSpace` intervals must have a finite, positive coordinate
  span. All `IntegerSpace` bounds must fit NumPy `RandomState`'s platform-dependent
  C-long sampling dtype (`numpy.iinfo("l")`), and distinct log bounds must not
  collapse after float/log conversion. Rescale unsupported intervals or use a
  custom space for different arithmetic. No deprecation shim is provided:
  retaining these declarations would preserve sampling failures, division by
  zero, or non-finite distances.
- Replaced `CSAOptimizer.propose_candidate(state)` with `emit_proposal(state)`.
  Overrides now return `(proposal, tracks_generation, planned_provenance, state)`:
  the first item is an issued `Proposal`, not a raw candidate. The returned state
  must already contain its allocated ID and pending registration, plus queue
  advancement and generation tracking for generated children. Leave provenance
  binding to `ask()`, which still registers it at the end of the batch.
  No compatibility shim is retained: issuance must allocate the ID and register
  the proposal in one state transition, which the old raw-candidate contract did
  not guarantee. Ordinary `ask()`/`tell()` callers do not need to change.

### Changed

- Reduced framework overhead in CSA bank updates, structured distance queries,
  proposal processing, and Study execution, including local-search setup for
  custom kernels. For supported inputs, these optimizations preserve distance
  arithmetic, search trajectories, RNG streams, evaluation budgets, tracing, and
  checkpoint formats.
  Custom metric and kernel hooks retain their behavior. Initial crowding queries
  and cutoff changes still require quadratic work in bank size.
- Reorganized the documentation around step-by-step tutorials and focused task
  guides, with separate conceptual explanations and reference contracts.
  Added guides for checkpoint/resume, exact-async evaluation, Joblib worker
  problem reuse, and permutation optimization.

### Fixed

- Joblib's `loky` backend can now return local-search refinements with large
  integer or floating-point candidates without failing to deserialize them.
  Both `per_request` and `worker_session` problem transport modes are supported.
- CSA generation tracing no longer fails when a perturbation schedule has no
  mutation family. Regular-only, initial-only, and combined regular/initial
  schedules can now be traced without changing their proposals or RNG state.

## [0.2.0] - 2026-07-29

### Breaking

- Exact-async and stale-async study entry points now raise `TypeError`, rather
  than `ValueError`, when configured with a kernel that does not satisfy their
  required `DirectKernel` contract.
- CSA cutoff schedule construction now rejects non-finite numeric settings and
  boolean values supplied where numeric counts or magnitudes are required, and
  direct reduction rejects malformed runtime cutoff pairs. Accepted numeric
  magnitudes are normalized to canonical floats. No deprecation path is provided
  because retaining malformed settings would preserve states that cannot safely
  participate in cutoff advancement.
- `CSAOptimizer.infer_score_gap_for_entries(...)` now returns `None` when the
  spread of finite bank values exceeds the representable float range, rather
  than returning a non-finite value. Treat `None` as unavailable score-gap
  evidence, as already permitted by the return type. No compatibility path is
  retained because non-finite gaps violate the cutoff-state contract and can
  trigger false recovery decisions.
- CSA proposal adaptation now records final-bank survival efficiency per logical
  evaluation cost instead of raw objective deltas. `CSAProposalPolicy.score_decay`
  is renamed to `adaptation_decay`, and proposal-state checkpoint statistics now
  store `discounted_survival_efficiency` together with `discounted_observation_weight` so
  allocation can use decayed survival efficiency rather than exposure-dependent
  totals. No old checkpoint migration is provided because retaining the raw-score
  state would preserve scale-dependent policy behavior. The `score_decay` name is
  not retained as an alias because decay now advances over generation-level
  bounded adaptation evidence rather than per-outcome score deltas; requiring
  `adaptation_decay`
  makes that semantic migration explicit. Construct new checkpoints under the
  revised policy and replace custom `score_decay=` arguments with
  `adaptation_decay=`. Proposal-family trace artifacts expose
  `effective_survival_efficiency`.
  Proposal update indices and leaf failure streaks now advance per completed
  generation rather than per outcome, and the CSA engine checkpoint version is
  `2`. An enabled policy now emits the declared mutation-family counts without
  consuming family-selection RNG until every configured family has conclusive
  outcome evidence; the previous multinomial cold start is removed. Structured
  leaf selection likewise preserves operator-native candidates and RNG state
  until every currently editable leaf has direct mutation-outcome evidence,
  and retains the native path when the resulting weights remain equal.
- `CSABankUpdatePolicy.minimum_significant_score_gap` has been replaced by the
  dimensionless `minimum_significant_score_gap_ratio`. Significant bank updates
  are now measured relative to the larger previous/next bank score span, so
  positive affine objective transforms no longer change progression through
  this significance gate. No deprecation shim is provided because converting an
  absolute gap requires a representative bank score span that is unavailable at
  policy construction time, while retaining the old path would preserve the
  scale-dependent trajectory bug. As a migration starting point, use
  `ratio = old_gap / representative_score_span` from the target problem; there
  is no universal exact conversion across objective scales.
- Removed the obsolete generic request-aligned record API from the root and
  artifact facades. `EvaluationRecord`, `InteractionEvaluationRecord`, and
  `RequestAlignedEvaluationRecord` are no longer public entry points; use
  request-free protocol payloads plus `variopt.artifacts.EvaluationSuccess`
  and terminal artifacts, or the concrete `Observation` and
  `ObjectiveVectorRecord` compatibility projections where those concrete views
  are required.
- `KernelDiagnostics` and `KernelStatus` are supported through the root facade
  and `variopt.artifacts` only. Imports such as
  `from variopt.kernel import KernelDiagnostics` now fail; use
  `from variopt import KernelDiagnostics, KernelStatus` or
  `from variopt.artifacts import KernelDiagnostics, KernelStatus` instead.
- `Study.run(...)` and `Study.optimize(...)` now default
  `count_evaluation_cost=True`. Evaluation budgets are charged against reported
  logical evaluation cost, including inner local-search evaluations, rather than
  only the number of returned attempt slots. Code that intentionally wants
  outer-attempt-slot counting must pass `count_evaluation_cost=False`.
- Study execution now raises `EvaluationBudgetExhausted` instead of silently
  assimilating a step whose reported evaluation cost exceeds the remaining hard
  budget. When `stop_at_checkpoint_boundary=True` and a checkpoint-safe snapshot
  has already been reached, that snapshot is returned instead of assimilating
  the over-budget step.
- Structured spaces now enforce canonical candidate form consistently.
  Composite validation no longer coerces integer real leaves, categorical
  normalization returns the declared choice object, categorical validation
  rejects equal-but-different scalar runtime types, and non-finite categorical
  float choices or non-canonical structured scalar values are rejected at the
  relevant space boundary.
- Structured space declarations now reject more malformed metadata at
  construction time. `RealSpace` bounds must be canonical `float` values,
  `ArraySpace.length` must be a positive canonical `int`, and structured
  candidate JSON codecs reject cyclic or excessively deep container payloads
  instead of relying on interpreter recursion limits.
- CSA checkpoint JSON codecs now fail loudly on malformed numeric payloads.
  Boolean values are no longer accepted where checkpoint fields require JSON
  integers or numbers, and non-finite bank/growth/clustering numeric values are
  rejected instead of being restored as runtime state. Durable checkpointing is
  the explicit JSON-safe `to_dict()` / `from_dict()` surface; pickle is not a
  supported persistence or compatibility boundary.
- Runtime artifact ingress now rejects malformed numeric and refinement
  provenance payloads consistently. `Observation.from_objective_value(...)`,
  `ObjectiveVectorRecord`, and async evaluator `wait(...)` boundaries reject
  booleans-as-numbers and non-finite floats, and `CandidateRefinement` requires
  `changed_leaf_paths` to be a sequence of tuple leaf paths with canonical
  `int` or `str` segments.
- `Study` orchestration now requires native attempt-aware evaluator capability.
  Custom evaluators used through `Study` must expose `evaluate_attempts(...)`
  for synchronous execution, or attempt-batch session hooks for async execution.
  Direct `Evaluator.evaluate(...)` and legacy `EvaluationOutcome` streams remain
  available on the evaluator facade, but `Study` no longer adapts outcome-only
  batches or sessions into attempt batches.
- `Study` now separates evaluator/kernel payload attempts from run-method
  feedback records. Scalar and vector protocols may return request-free
  `ObservationPayload` or `ObjectiveVectorPayload` attempts; `Study`
  materializes successful payloads into request-aligned records immediately
  before `RunMethod.tell_attempts(...)` in sync, exact-async, and stale-async
  execution. Custom materializers must preserve attempt slot count, slot order,
  success/failure variants, request identity, evaluation counts, refinements,
  diagnostics, and failure metadata while projecting successful payloads into
  request-aligned records. The public `Study[...]` generic type therefore has
  separate payload and feedback-record axes.
- Custom `RunMethod` implementations that need `Study` feedback must now
  consume `tell_attempts(EvaluationAttemptBatch)`. The previous outcome-stream
  assimilation hook is no longer adapted by `Study`; third-party `RunMethod`
  subclasses should override `tell_attempts(...)` directly, especially when
  recorded failures require proposal cleanup or partial-generation handling.
- Native GA, clearing GA, species-conserving GA, and restricted-tournament GA
  manual `ask(...)` / `tell(...)` loops now share
  `variopt.algorithms.population.GenerationalGAOptimizerState` instead of
  variant-local state classes such as `GAOptimizerState`,
  `ClearingGAOptimizerState`, `SpeciesGAOptimizerState`, and
  `RestrictedTournamentGAOptimizerState`. Import state artifacts from
  `variopt.algorithms.population`; deep variant `state` modules are no longer
  present. Code that inspected state internals should use
  `buffered_member_buffer` instead of `buffered_members`, and should read
  remaining queued proposals through `queued_proposals[queued_proposal_index:]`.
- `Problem(..., direction=...)` is now scalar-only constructor input. Pass
  `direction` only with `objective`, `Objective`, or
  `ObservationEvaluationProtocol` inputs; direction-free `EvaluationProtocol`
  implementations must omit it or pass `None`. Internally,
  `Problem.direction` remains a concrete `OptimizationDirection` and defaults
  unspecified scalar directions to `OptimizationDirection.MINIMIZE`.

### Changed

- Direct scalar sequential optimization now reuses canonical success artifacts
  across run-method assimilation, checkpoint projection, and terminal result
  construction. Exact built-in CSA success batches bypass redundant
  attempt-record materialization; failure-aware and customized run methods
  retain the full attempt path.
- CSA bank admission, crowding, clustering, growth, and seed-selection distance
  queries now reuse an operation-local encoded geometry view for exact built-in
  array, tuple, and record spaces. Bank candidates are encoded once per update
  snapshot, trial candidates once per admission, and rebases retain only
  identity-aligned encodings. Scalar leaf and permutation spaces keep their
  lower-overhead validated geometry paths; custom metrics and unsupported spaces
  retain the generic distance contract.
- Algorithm-family imports now defer SciPy backend loading until SciPy-backed
  local search or CSA clustering actually executes. Importing population-only
  algorithm surfaces no longer initializes SciPy.

- Outcome-aligned CSA proposal adaptation remains an explicit opt-in after a
  parity-corrected rerun of the preregistered equal-budget development panel did
  not satisfy the promotion gate for either a named preset or the default. It
  preserved final-bank diversity in more pairs, while fixed scheduling produced
  better best-observed objective values in more pairs. Fixed scheduling remains
  the supported default.

### Added

- `Problem` now accepts a typed scalar callable directly through `objective=`
  and normalizes it at construction into the existing `Objective` and
  evaluation-protocol path. Existing direction, failure, accounting,
  diagnostics, and evaluator behavior is unchanged; `Problem.name` remains the
  human-facing label. Picklable functions defined at an importable module level
  are the conservative choice for process and MPI portability.
- Added `CSAOptimizer.configuration_manifest(...)` and the supported
  `CSAConfigurationManifest`, `CSAComponentDescriptor`, and
  `CSAConfigurationResolutionError` artifacts. The versioned manifest records
  resolved optimizer-side CSA configuration as canonical JSON, provides a
  content fingerprint, and requires explicit caller provenance for custom
  components without treating that assertion as executable equivalence or a
  complete run identity.
- Synchronous `Study.run(...)` and `Study.optimize(...)` can now dispatch
  explicitly eligible SciPy and structured local-search kernels as bounded
  request-local episodes through `SequentialEvaluator` and `JoblibEvaluator`.
  Hard evaluation capacity is partitioned fairly across the batch, worker
  completion order does not affect assimilation, and unsupported kernels,
  evaluators, or unbounded synchronous episodes retain coordinator execution.
  `ScipyMinimizeKernel.max_evaluations` is the explicit objective-call cap that
  enables this dispatch; `max_iterations` remains a separate SciPy
  algorithm-step setting. MPI retains coordinator episode execution, while
  study-level exact-async and stale-async paths remain `DirectKernel`-only.
  Completed batches refund unused reserved capacity; unresolved worker failures
  conservatively retain their reservation.
- `JoblibEvaluator` now supports the explicit
  `problem_transport="worker_session"` mode for synchronous runs. The opt-in
  mode serializes one problem snapshot per run scope and reuses a single
  decoded generation in each loky worker, while the default `per_request` mode
  preserves existing transport semantics. `cloudpickle>=3.1.0` is now a direct
  runtime dependency for this cold-path snapshot transport, and the Joblib
  runtime floor is now `1.5.0` so worker replacement uses the supported loky
  idle-timeout contract.
- Added `CSALocalRouteCutoffSchedule`, an opt-in CSA cutoff schedule that keeps
  fixed exponential annealing as its backbone while bounding decay speed from
  the current local share of full-bank transition routes. Fixed cutoff
  annealing remains the default for both named presets. `CSACutoffObservation`
  is exported from the advanced CSA facade for custom schedule type hints.
- Added pre-commit quality gates for Ruff linting, Ruff formatting, and
  basedpyright standard-mode type checking, plus a scheduled workflow that opens
  hook-version update pull requests.
- Added a scheduled and manually dispatchable dependency canary workflow that
  resolves the latest compatible dependencies, builds the docs and wheel, and
  smokes the installed base and MPI extras without treating `uv.lock` as release
  metadata.
- `variopt.algorithms.population` now exposes
  `GenerationalGAOptimizerState`, `GenerationalGAMemberBuffer`,
  `GenerationalGAPopulationMember`, and `GenerationalGAVariant` as supported
  type-hint/runtime state artifacts for manual generational-GA `ask(...)` /
  `tell(...)` loops. The state uses a queued-proposal cursor and immutable
  member buffer to avoid repeated split-batch tuple copies.
- Added `stop_at_checkpoint_boundary=True` for `Study.run(...)` and
  `Study.optimize(...)` so CSA runs can return the latest checkpoint-safe state
  when the budget ends or is exhausted inside an unsafe generation segment.
- Structured spaces now expose validated-candidate leaf traversal hooks used by
  built-in CSA, DE, local-search, geometry, and projection hot loops to avoid
  repeated full-candidate validation after an operation-level validation
  boundary.
- Added `EvaluationAttempt`, `EvaluationSuccess`, `EvaluationFailure`,
  `EvaluationExceptionSnapshot`, and `EvaluationAttemptBatch` artifacts for
  request-aligned recording of successful evaluations and user-code evaluation
  failures without mixing failures into successful records.
- Added request-free `ObservationPayload` and `ObjectiveVectorPayload`
  artifacts plus `materialize_success_record(...)`,
  `materialize_success_records(...)`, and
  `materialize_attempt_batch_records(...)` helpers for projecting successful
  payload attempts into request-aligned feedback records.
- Added `RunMethod.tell_attempts(...)` and
  `UnsupportedEvaluationFailureError` so optimizers can distinguish success-only
  attempt batches from recorded evaluation failures at the assimilation boundary.
- Added `RunExecutionFailed` so hard study execution failures carry partial
  report/state and checkpoint-safe report/state projections when available.
- CI now covers Python 3.10 through 3.13, smokes built wheel imports from an
  installed environment, checks joblib/loky private retry surfaces for drift,
  and verifies the optional MPI extra can be installed and imported.
- Built-in sequential, joblib, async joblib, and MPI evaluators now expose
  `evaluate_attempts(...)` hooks that return `EvaluationAttemptBatch` values and
  preserve user-code evaluation failures separately from successful attempts.
- Direct and built-in local-search kernels now use `EvaluationAttemptBatch`
  runner/result contracts. Failed inner local-search trials are charged to the
  visible top-level attempt's `evaluation_count` and summarized in
  `KernelDiagnostics`; if no local-search attempt succeeds, the top-level slot
  remains an `EvaluationFailure`.
- Attempt-aware `EvaluationAttemptBatch` now stores ordered attempt slots as its
  authoritative state and exposes request/outcome/failure index views as derived
  projections.
- Added `EvaluationAttemptMaterializer` and
  `DefaultEvaluationAttemptMaterializer` for integrations that need to describe
  the typed payload-attempt to feedback-record projection used by `Study`
  orchestration.

### Fixed

- Checkpoint-safe direct scalar `Study.optimize(...)` runs now retain the direct
  execution path while preserving generic rollback, failure projection, and
  budget-accounting semantics. Exact `DirectKernel` runs no longer compute
  unobservable proposal kernel hints, and scalar normalization failures are
  recorded through the same attempt boundary as generic sequential execution.
- CSA diversity-aware seed selection now applies its average-distance
  eligibility threshold to every remaining candidate and remains defined for
  large finite distances. Weighted partner-selection documentation now
  accurately describes its inverse-distance and zero-distance behavior.
- Bounded the docs extra to MkDocs 1.x so dependency canaries do not pick the
  future MkDocs 2.x line without an explicit documentation-stack migration.
- `TupleSpace` and `RecordSpace` now compare by their declared child spaces
  instead of object identity, so composite `Problem` equality matches scalar
  and array space value-object behavior.
- CSA bank distance queries now use the structured validated-candidate geometry
  path after the optimizer validates observed candidates at the `tell(...)`
  boundary, avoiding repeated public distance validation in canonical bank hot
  loops.
- CSA now preserves custom structured diversity metric overrides and rejects
  built-in structured diversity metrics whose space does not match the optimizer
  space before using the validated-distance fast path.
- `Trace(events=...)` now copies mutable event sequences into the immutable
  tuple form used by terminal artifacts, matching the other run-artifact
  constructors.
- Built-in local-search kernels now preserve inner failed-attempt diagnostics
  even when the successful attempt itself did not emit base kernel diagnostics,
  while still omitting diagnostics objects that carry no signal.
- Checkpoint-safe `Study.run(...)` execution now stores safe snapshots as
  history cut points instead of eagerly rebuilding full success, failure, and
  trace tuples at every safe step.
- Stale-async `Study.run(...)` and `Study.optimize(...)` now reject negative
  `max_evaluations` before opening evaluator sessions, matching sync execution.
- Stale-async `RunExecutionFailed.partial_report` now includes completed groups
  that were materialized before `RunMethod.tell_attempts(...)` failed, while
  `partial_state` remains at the pre-assimilation state.
- Stale-async runs with `stop_at_checkpoint_boundary=True` no longer open
  refill sessions after reaching the requested checkpoint-safe boundary; any
  already-active sessions are cancelled before returning the safe report/state.
- Terminal artifact pickle restoration now rejects mismatched current-state
  field counts and exact-shape states that violate terminal accounting,
  best-success, or nondominated-frontier invariants.
- Hard-failure checkpoint-safe report construction now reuses the checkpoint
  cut-point projection while preserving the original execution exception if
  recovery report materialization fails.
- `CSAOptimizer` now consumes recorded failed attempts from pending proposal,
  generation, and proposal-attribution lifecycle state without inserting failed
  candidates into CSA banks or adaptive score evidence. GA and DE-family
  population optimizers continue to reject failure assimilation explicitly until
  a partial-generation policy is defined for them.

## [0.1.0] - 2026-06-15

Initial tagged release of the public `variopt` package surface.

### Added

- **Structured spaces** under `variopt.spaces`: `RealSpace`, `IntegerSpace`,
  `CategoricalSpace`, `RecordSpace`, `ArraySpace`, and the
  `StructuredSearchSpace` protocol.
- **Study orchestration** under `variopt.study`: `Study.optimize(...)` for
  scalar problems and `Study.run(...)` for generic evaluation-protocol
  problems.
- **CSA** under `variopt.algorithms.population`: `CSAOptimizer` with the
  `variopt` and `joung_2018` presets and a `from_space_defaults(...)`
  space-derived entry point. Advanced policy and schedule types are exposed
  under `variopt.algorithms.population.csa`.
- **Native population optimizers**: `DifferentialEvolutionOptimizer`,
  `GeneticAlgorithmOptimizer`, `ClearingGeneticAlgorithmOptimizer`,
  `RestrictedTournamentGeneticAlgorithmOptimizer`, and
  `SpeciesConservingGeneticAlgorithmOptimizer`.
- **Local-search kernels**: `ScipyMinimizeKernel` for continuous structured
  spaces (`L-BFGS-B`, `Powell`) and structured discrete local-search kernels
  for hill-climb, stochastic-neighborhood, scheduled, variable-neighborhood,
  and iterated local search.
- **Evaluators** under `variopt.evaluators`: `SequentialEvaluator`,
  `JoblibEvaluator`, `AsyncJoblibEvaluator`, and `MpiEvaluator` (via the
  `[mpi]` extra).
