"""Tests for sync and general Study facade behavior."""

import pickle
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Protocol, TypeAlias, TypeVar, cast, runtime_checkable

import pytest
from typing_extensions import override

import variopt.study.assimilation as study_assimilation
from tests.problem_artifact_support import square_objective_value
from tests.study_support import (
    BatchQueueOptimizer,
    BatchQueueOptimizerState,
    ContextAwareBatchQueueOptimizer,
    CountingObjective,
    DecrementKernel,
    FailingCandidateObjective,
    FailureRecordingBatchQueueOptimizer,
    FailureRecordingBatchQueueOptimizerState,
    HardFailingEvaluator,
    LabelBatchQueueOptimizer,
    LabelBatchQueueOptimizerState,
    LabelProtocol,
    LabelRecord,
    MisorderedEvaluator,
    OutcomeAwareBatchQueueOptimizer,
    OutOfOrderAsyncEvaluator,
    RecordingExecutionResourcesKernel,
    RecordingKernel,
    RefinementKernel,
    ScoringKernel,
    ShiftedObservationProtocol,
    SpaceOwnedEqualityCandidate,
    SpaceOwnedEqualityObjective,
    SpaceOwnedEqualityOptimizer,
    SpaceOwnedEqualityOptimizerState,
    SpaceOwnedEqualityRefinementKernel,
    SpaceOwnedEqualitySpace,
    SquareObjective,
)
from variopt import (
    CandidateRefinement,
    EvaluationAttemptBatch,
    EvaluationBudgetExhausted,
    EvaluationRequest,
    IntegerSpace,
    Objective,
    Observation,
    OptimizationDirection,
    Problem,
    Proposal,
    RunExecutionFailed,
    RunReport,
    Study,
)
from variopt.algorithms.population import CSAOptimizer
from variopt.algorithms.population.csa.engine.state import CSAEngineState
from variopt.artifacts import (
    DefaultEvaluationAttemptMaterializer,
    EvaluationAttemptMaterializer,
    EvaluationFailure,
    EvaluationSuccess,
    ObservationPayload,
    ProposalEvaluationSpec,
    Trace,
    TraceEvent,
)
from variopt.evaluators import JoblibEvaluator, SequentialEvaluator
from variopt.execution import (
    EXACT_ASYNC_EXECUTION_MODEL,
    SEQUENTIAL_EXECUTION_MODEL,
    NestedParallelismPolicy,
)
from variopt.kernel import (
    DirectKernel,
    Kernel,
    ProposalBatchQuery,
    ProposalLocalSearchContext,
)
from variopt.study.common import CheckpointSafeRunSnapshot, build_evaluation_requests
from variopt.study.execution import (
    _supports_direct_scalar_sequential_path,
    evaluate_attempts_sync,
    materialize_scalar_run_result,
)
from variopt.study.failures import (
    build_checkpoint_safe_report_or_raise_cause,
    build_run_report_or_raise_cause,
)

ScalarBatchStudy: TypeAlias = Study[
    int,
    int,
    BatchQueueOptimizerState,
    ObservationPayload,
    Observation[int],
]
FailureRecordingStudy: TypeAlias = Study[
    int,
    int,
    FailureRecordingBatchQueueOptimizerState,
    ObservationPayload,
    Observation[int],
]
LabelStudy: TypeAlias = Study[
    int,
    int,
    LabelBatchQueueOptimizerState,
    LabelRecord,
    LabelRecord,
]
SpaceOwnedEqualityStudy: TypeAlias = Study[
    int | SpaceOwnedEqualityCandidate,
    SpaceOwnedEqualityCandidate,
    SpaceOwnedEqualityOptimizerState,
    ObservationPayload,
    Observation[SpaceOwnedEqualityCandidate],
]
TestOutcomeCandidateT = TypeVar("TestOutcomeCandidateT")


@runtime_checkable
class BatchQueueRunFailure(Protocol):
    """Typed shape for hard-failure assertions over batch-queue study runs."""

    partial_report: RunReport[int, Observation[int]]
    partial_state: BatchQueueOptimizerState
    checkpoint_safe_report: RunReport[int, Observation[int]] | None
    checkpoint_safe_state: BatchQueueOptimizerState | None
    cause: Exception


@runtime_checkable
class FailureRecordingRunFailure(Protocol):
    """Typed shape for hard failures over failure-recording run methods."""

    partial_report: RunReport[int, Observation[int]]
    partial_state: FailureRecordingBatchQueueOptimizerState
    checkpoint_safe_report: RunReport[int, Observation[int]] | None
    checkpoint_safe_state: FailureRecordingBatchQueueOptimizerState | None
    cause: Exception


class TraceFactoryCounter:
    """Trace factory fixture that records materialization calls."""

    calls: list[tuple[TraceEvent, ...]]

    def __init__(self) -> None:
        self.calls = []

    def __call__(
        self,
        *,
        events: tuple[TraceEvent, ...] = (),
    ) -> Trace:
        self.calls.append(tuple(events))
        return Trace(events=events)


class UnpicklableRuntimeError(RuntimeError):
    """RuntimeError carrying deliberately unpicklable local state."""

    _callback: Callable[[], None]

    def __init__(self) -> None:
        """Create an exception that pickle must reject instead of stringifying."""
        super().__init__("unpicklable cause")
        self._callback = lambda: None


class UnsafeCheckpointBatchQueueOptimizer(BatchQueueOptimizer):
    """Batch-queue optimizer that never exposes a checkpoint-safe state."""

    @override
    def is_checkpoint_safe_state(self, state: BatchQueueOptimizerState) -> bool:
        _ = state
        return False


class TwoStepCheckpointBatchQueueOptimizer(BatchQueueOptimizer):
    """Batch-queue optimizer with a safe boundary after every two tells."""

    @override
    def is_checkpoint_safe_state(self, state: BatchQueueOptimizerState) -> bool:
        return len(state.tell_history) % 2 == 0


class TellFailingFailureRecordingBatchQueueOptimizer(
    FailureRecordingBatchQueueOptimizer
):
    """Failure-recording optimizer that fails during attempt assimilation."""

    _fail_on_tell_call: int

    def __init__(
        self,
        proposal_batches: list[tuple[Proposal[int], ...]],
        *,
        fail_on_tell_call: int = 1,
    ) -> None:
        """Create an optimizer that fails on a selected tell-attempt call."""
        if fail_on_tell_call < 1:
            msg = "fail_on_tell_call must be positive"
            raise ValueError(msg)
        super().__init__(proposal_batches)
        self._fail_on_tell_call = fail_on_tell_call

    @override
    def tell_attempts(
        self,
        state: FailureRecordingBatchQueueOptimizerState,
        attempts: EvaluationAttemptBatch[TestOutcomeCandidateT, Observation[int]],
    ) -> FailureRecordingBatchQueueOptimizerState:
        tell_call = len(state.tell_history) + 1
        if tell_call != self._fail_on_tell_call:
            return super().tell_attempts(state, attempts)

        _ = attempts
        msg = "forced sync tell failure"
        raise RuntimeError(msg)


class SequencedEvaluationCountKernel(
    Kernel[
        ProposalBatchQuery[int, int, ObservationPayload],
        EvaluationAttemptBatch[int, ObservationPayload],
    ],
):
    """Kernel that reports one configured logical cost per run call."""

    _evaluation_counts: tuple[int, ...]
    _call_count: int

    def __init__(self, evaluation_counts: Sequence[int]) -> None:
        self._evaluation_counts = tuple(evaluation_counts)
        self._call_count = 0

    @override
    def run(
        self,
        query: ProposalBatchQuery[int, int, ObservationPayload],
        runner: Callable[
            [ProposalBatchQuery[int, int, ObservationPayload]],
            EvaluationAttemptBatch[int, ObservationPayload],
        ],
    ) -> EvaluationAttemptBatch[int, ObservationPayload]:
        _ = runner
        if self._call_count >= len(self._evaluation_counts):
            raise AssertionError("sequenced kernel called too many times")

        evaluation_count = self._evaluation_counts[self._call_count]
        self._call_count += 1
        successes: list[EvaluationSuccess[int, ObservationPayload]] = []
        for proposal_index, proposal in enumerate(query.proposals):
            proposal_evaluation_spec = None
            if query.proposal_evaluation_specs is not None:
                proposal_evaluation_spec = query.proposal_evaluation_specs[
                    proposal_index
                ]
            request = EvaluationRequest(
                proposal=proposal,
                proposal_evaluation_spec=proposal_evaluation_spec,
            )
            payload = ObservationPayload.from_objective_value(
                value=float(proposal.candidate * proposal.candidate),
                direction=query.problem.direction,
            )
            successes.append(
                EvaluationSuccess(
                    request=request,
                    payload=payload,
                    evaluation_count=evaluation_count,
                )
            )

        return EvaluationAttemptBatch(attempts=tuple(successes))


class KeyboardInterruptObjective(Objective[int]):
    """Objective that raises KeyboardInterrupt for propagation tests."""

    @override
    def evaluate(self, candidate: int) -> float:
        _ = candidate
        raise KeyboardInterrupt


class NonFiniteObjective(Objective[int]):
    """Objective that returns a scalar rejected during payload normalization."""

    @override
    def evaluate(self, candidate: int) -> float:
        _ = candidate
        return float("nan")


class CountingObservationMaterializer(
    EvaluationAttemptMaterializer[int, ObservationPayload, Observation[int]],
):
    """Observation materializer that records optimize/run boundary calls."""

    calls: int
    _default: DefaultEvaluationAttemptMaterializer[int]
    _value_offset: float

    def __init__(self, *, value_offset: float = 0.0) -> None:
        self.calls = 0
        self._default = DefaultEvaluationAttemptMaterializer()
        self._value_offset = value_offset

    @override
    def materialize_attempts(
        self,
        attempts: EvaluationAttemptBatch[int, ObservationPayload],
    ) -> EvaluationAttemptBatch[int, Observation[int]]:
        self.calls += 1
        materialized_attempts = self._default.materialize_attempts(attempts)
        if self._value_offset == 0.0:
            return materialized_attempts

        shifted_attempts: list[
            EvaluationSuccess[int, Observation[int]] | EvaluationFailure[int]
        ] = []
        for attempt in materialized_attempts.attempts:
            if isinstance(attempt, EvaluationFailure):
                shifted_attempts.append(attempt)
                continue

            observation = attempt.payload
            shifted_observation = Observation(
                request=observation.request,
                candidate=observation.candidate,
                value=observation.value + self._value_offset,
                score=observation.score + self._value_offset,
                elapsed_seconds=observation.elapsed_seconds,
            )
            shifted_attempts.append(attempt.with_payload(shifted_observation))

        return EvaluationAttemptBatch(attempts=tuple(shifted_attempts))


class RepeatingSubqueryKernel(
    Kernel[
        ProposalBatchQuery[int, int, ObservationPayload],
        EvaluationAttemptBatch[int, ObservationPayload],
    ],
):
    """Kernel that intentionally reuses one trial subquery object."""

    @override
    def run(
        self,
        query: ProposalBatchQuery[int, int, ObservationPayload],
        runner: Callable[
            [ProposalBatchQuery[int, int, ObservationPayload]],
            EvaluationAttemptBatch[int, ObservationPayload],
        ],
    ) -> EvaluationAttemptBatch[int, ObservationPayload]:
        subquery = ProposalBatchQuery(
            problem=query.problem,
            proposals=(Proposal(candidate=max(0, query.proposals[0].candidate - 1)),),
            execution_resources=query.execution_resources,
        )
        first_success = runner(subquery).successes[0]
        second_success = runner(subquery).successes[0]
        refined_candidate = second_success.request.candidate
        refinement = None
        if refined_candidate != query.proposals[0].candidate:
            refinement = CandidateRefinement(
                source_candidate=query.proposals[0].candidate,
                refined_candidate=refined_candidate,
                changed_leaf_paths=((),),
            )
        proposal_evaluation_spec = None
        if query.proposal_evaluation_specs is not None:
            proposal_evaluation_spec = query.proposal_evaluation_specs[0]
        request = EvaluationRequest(
            proposal=Proposal(
                candidate=refined_candidate,
                proposal_id=query.proposals[0].proposal_id,
            ),
            proposal_evaluation_spec=proposal_evaluation_spec,
        )
        payload = ObservationPayload.from_objective_value(
            value=second_success.payload.value,
            direction=query.problem.direction,
            elapsed_seconds=second_success.payload.elapsed_seconds,
        )
        success = EvaluationSuccess(
            request=request,
            payload=payload,
            evaluation_count=(
                first_success.evaluation_count + second_success.evaluation_count
            ),
            refinement=refinement,
        )
        return EvaluationAttemptBatch(
            attempts=(success,),
        )


class PayloadRefinementKernel(
    Kernel[
        ProposalBatchQuery[int, int, ObservationPayload],
        EvaluationAttemptBatch[int, ObservationPayload],
    ],
):
    """Kernel that returns refined scalar payloads before record materialization."""

    @override
    def run(
        self,
        query: ProposalBatchQuery[int, int, ObservationPayload],
        runner: Callable[
            [ProposalBatchQuery[int, int, ObservationPayload]],
            EvaluationAttemptBatch[int, ObservationPayload],
        ],
    ) -> EvaluationAttemptBatch[int, ObservationPayload]:
        refined_candidate = query.proposals[0].candidate - 1
        refined_proposal = Proposal(
            candidate=refined_candidate,
            proposal_id=query.proposals[0].proposal_id,
        )
        subquery = ProposalBatchQuery(
            problem=query.problem,
            proposals=(refined_proposal,),
            execution_resources=query.execution_resources,
            proposal_evaluation_specs=query.proposal_evaluation_specs,
        )
        refined_success = runner(subquery).successes[0]
        refinement = CandidateRefinement(
            source_candidate=query.proposals[0].candidate,
            refined_candidate=refined_candidate,
            changed_leaf_paths=((),),
        )
        return EvaluationAttemptBatch(
            attempts=(
                EvaluationSuccess(
                    request=refined_success.request,
                    payload=refined_success.payload,
                    evaluation_count=refined_success.evaluation_count,
                    refinement=refinement,
                ),
            ),
        )


class LocalProposalEvaluationSpec(ProposalEvaluationSpec):
    """Request metadata marker for direct-scalar fast-path tests."""


class StaticProposalSpecOptimizer(BatchQueueOptimizer):
    """Batch-queue optimizer that returns a fixed proposal-spec batch."""

    _proposal_evaluation_specs: tuple[ProposalEvaluationSpec | None, ...]

    def __init__(
        self,
        *,
        proposal_batches: list[tuple[Proposal[int], ...]],
        proposal_evaluation_specs: tuple[ProposalEvaluationSpec | None, ...],
    ) -> None:
        super().__init__(proposal_batches)
        self._proposal_evaluation_specs = proposal_evaluation_specs

    @override
    def proposal_evaluation_specs(
        self,
        state: BatchQueueOptimizerState,
        proposals: Sequence[Proposal[int]],
    ) -> tuple[ProposalEvaluationSpec | None, ...] | None:
        _ = state, proposals
        return self._proposal_evaluation_specs


class StaticKernelHintOptimizer(BatchQueueOptimizer):
    """Batch-queue optimizer that returns a fixed kernel-hint batch."""

    _proposal_kernel_hints: tuple[ProposalLocalSearchContext | None, ...]

    def __init__(
        self,
        *,
        proposal_batches: list[tuple[Proposal[int], ...]],
        proposal_kernel_hints: tuple[ProposalLocalSearchContext | None, ...],
    ) -> None:
        super().__init__(proposal_batches)
        self._proposal_kernel_hints = proposal_kernel_hints

    @override
    def proposal_kernel_hints(
        self,
        state: BatchQueueOptimizerState,
        proposals: Sequence[Proposal[int]],
    ) -> tuple[ProposalLocalSearchContext | None, ...] | None:
        _ = state, proposals
        return self._proposal_kernel_hints


class RequestAwareObjective(Objective[int]):
    """Objective that relies on the canonical request evaluation protocol."""

    direct_evaluation_count: int
    request_evaluation_count: int

    def __init__(self) -> None:
        self.direct_evaluation_count = 0
        self.request_evaluation_count = 0

    @override
    def evaluate(self, candidate: int) -> float:
        self.direct_evaluation_count += 1
        return float(-(candidate * candidate))

    @override
    def evaluate_request(
        self,
        request: EvaluationRequest[int],
        *,
        direction: OptimizationDirection,
    ) -> ObservationPayload:
        self.request_evaluation_count += 1
        spec_bonus = (
            100.0
            if isinstance(request.proposal_evaluation_spec, LocalProposalEvaluationSpec)
            else 0.0
        )
        return ObservationPayload.from_objective_value(
            value=float(request.candidate) + spec_bonus,
            direction=direction,
        )


class StudyTests:
    """Coverage for sync and execution-model-agnostic Study behavior."""

    def test_run_execution_failed_pickle_round_trip_preserves_partial_state(
        self,
    ) -> None:
        proposal = Proposal(candidate=2, proposal_id="p-ok")
        observation = Observation(
            proposal=proposal,
            candidate=2,
            value=4.0,
            score=4.0,
        )
        success: EvaluationSuccess[int, Observation[int]] = EvaluationSuccess(
            request=observation.request,
            payload=observation,
        )
        failure_request: EvaluationRequest[int] = EvaluationRequest(
            proposal=Proposal(candidate=5, proposal_id="p-fail"),
        )
        failure: EvaluationFailure[int] = EvaluationFailure[int].from_exception(
            request=failure_request,
            exception=ValueError("objective failed"),
        )
        partial_report = RunReport[int, Observation[int]].from_successes(
            successes=(success,),
            evaluation_count=2,
            trace=Trace(
                events=(
                    TraceEvent(
                        kind="study.step",
                        message="completed 2 attempt(s): 1 succeeded, 1 failed",
                    ),
                ),
            ),
            failures=(failure,),
        )
        checkpoint_safe_report = RunReport[int, Observation[int]].from_successes(
            successes=(success,),
            evaluation_count=1,
            trace=Trace(
                events=(
                    TraceEvent(
                        kind="study.step",
                        message="completed 1 attempt(s): 1 succeeded, 0 failed",
                    ),
                ),
            ),
        )
        partial_state = BatchQueueOptimizerState(remaining_batches=())
        checkpoint_safe_state = BatchQueueOptimizerState(
            remaining_batches=(),
            tell_history=((observation,),),
        )
        cause = RuntimeError("forced hard failure")
        exception = RunExecutionFailed[
            int,
            BatchQueueOptimizerState,
            Observation[int],
        ](
            partial_report=partial_report,
            partial_state=partial_state,
            checkpoint_safe_report=checkpoint_safe_report,
            checkpoint_safe_state=checkpoint_safe_state,
            cause=cause,
        )
        exception.__cause__ = cause

        restored = cast(
            RunExecutionFailed[int, BatchQueueOptimizerState, Observation[int]],
            pickle.loads(pickle.dumps(exception)),
        )

        assert type(restored) is RunExecutionFailed
        assert restored.partial_report == partial_report
        assert restored.partial_state == partial_state
        assert restored.checkpoint_safe_report == checkpoint_safe_report
        assert restored.checkpoint_safe_state == checkpoint_safe_state
        assert type(restored.cause) is RuntimeError
        assert str(restored.cause) == "forced hard failure"
        assert restored.__cause__ is restored.cause
        assert str(restored) == "study execution failed: forced hard failure"

    def test_run_execution_failed_pickle_round_trip_without_checkpoint_projection(
        self,
    ) -> None:
        partial_state = BatchQueueOptimizerState(remaining_batches=())
        context = LookupError("outer context")
        exception = RunExecutionFailed[
            int,
            BatchQueueOptimizerState,
            Observation[int],
        ](
            partial_report=RunReport[int, Observation[int]](evaluation_count=0),
            partial_state=partial_state,
            checkpoint_safe_report=None,
            checkpoint_safe_state=None,
            cause=RuntimeError("plain hard failure"),
        )
        exception.__context__ = context
        exception.__suppress_context__ = True

        restored = cast(
            RunExecutionFailed[int, BatchQueueOptimizerState, Observation[int]],
            pickle.loads(pickle.dumps(exception)),
        )

        assert type(restored) is RunExecutionFailed
        assert restored.partial_report.evaluation_count == 0
        assert restored.partial_state == partial_state
        assert restored.checkpoint_safe_report is None
        assert restored.checkpoint_safe_state is None
        assert type(restored.cause) is RuntimeError
        assert str(restored.cause) == "plain hard failure"
        assert type(restored.__context__) is LookupError
        assert str(restored.__context__) == "outer context"
        assert restored.__suppress_context__ is True

    def test_run_execution_failed_pickle_round_trip_from_actual_optimize_failure(
        self,
    ) -> None:
        objective = CountingObjective()
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=objective,
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=99, proposal_id="p-1"),)],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(problem=problem, run_method=optimizer, evaluator=evaluator)

        try:
            _ = study.optimize(max_evaluations=1)
        except RuntimeError as raw_exception:
            assert isinstance(raw_exception, BatchQueueRunFailure)
            exception: BatchQueueRunFailure = raw_exception
            assert type(raw_exception) is RunExecutionFailed
            captured_exception = cast(
                RunExecutionFailed[int, BatchQueueOptimizerState, Observation[int]],
                raw_exception,
            )
        else:
            pytest.fail("expected invalid candidate hard failure")

        restored = cast(
            RunExecutionFailed[int, BatchQueueOptimizerState, Observation[int]],
            pickle.loads(pickle.dumps(captured_exception)),
        )

        assert type(restored) is RunExecutionFailed
        assert restored.partial_report == exception.partial_report
        assert restored.partial_state == exception.partial_state
        assert restored.checkpoint_safe_report == exception.checkpoint_safe_report
        assert restored.checkpoint_safe_state == exception.checkpoint_safe_state
        assert type(restored.cause) is ValueError
        assert restored.__cause__ is restored.cause
        assert objective.evaluation_count == 0

    def test_run_execution_failed_pickle_rejects_unpicklable_cause(self) -> None:
        exception = RunExecutionFailed[
            int,
            BatchQueueOptimizerState,
            Observation[int],
        ](
            partial_report=RunReport[int, Observation[int]](evaluation_count=0),
            partial_state=BatchQueueOptimizerState(remaining_batches=()),
            checkpoint_safe_report=None,
            checkpoint_safe_state=None,
            cause=UnpicklableRuntimeError(),
        )

        with pytest.raises(AttributeError, match="lambda"):
            _ = pickle.dumps(exception)

    def test_run_report_helper_rethrows_original_cause(self) -> None:
        request = EvaluationRequest(
            proposal=Proposal(candidate=1, proposal_id="p-1"),
        )
        record = Observation.from_objective_value(
            request=request,
            candidate=request.candidate,
            value=1.0,
            direction=OptimizationDirection.MINIMIZE,
        )
        success: EvaluationSuccess[int, Observation[int]] = EvaluationSuccess(
            request=request,
            payload=record,
        )
        cause = RuntimeError("original hard failure")

        with pytest.raises(RuntimeError, match="original hard failure") as exc_info:
            _ = build_run_report_or_raise_cause(
                cause=cause,
                successes=(success,),
                evaluation_count=0,
                trace=Trace(events=()),
                failures=(),
                candidate_equal=None,
            )

        assert exc_info.value is cause
        assert type(cause.__cause__) is ValueError

    def test_checkpoint_safe_report_helper_rethrows_original_cause(self) -> None:
        request = EvaluationRequest(
            proposal=Proposal(candidate=1, proposal_id="p-1"),
        )
        record = Observation.from_objective_value(
            request=request,
            candidate=request.candidate,
            value=1.0,
            direction=OptimizationDirection.MINIMIZE,
        )
        success: EvaluationSuccess[int, Observation[int]] = EvaluationSuccess(
            request=request,
            payload=record,
        )
        snapshot: CheckpointSafeRunSnapshot[int] = CheckpointSafeRunSnapshot(
            success_count=1,
            failure_count=0,
            trace_event_count=0,
            evaluation_count=0,
            state=3,
        )
        cause = RuntimeError("original hard failure")

        def candidate_equal(left_candidate: int, right_candidate: int) -> bool:
            return left_candidate == right_candidate

        with pytest.raises(RuntimeError, match="original hard failure") as exc_info:
            _ = build_checkpoint_safe_report_or_raise_cause(
                cause=cause,
                snapshot=snapshot,
                successes=(success,),
                failures=(),
                trace_events=(),
                candidate_equal=candidate_equal,
            )

        assert exc_info.value is cause
        assert type(cause.__cause__) is ValueError

    def test_study_canonicalizes_missing_kernel_to_direct_kernel(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=3, proposal_id="p-1"),)],
        )
        evaluator = SequentialEvaluator[int, int]()

        study: ScalarBatchStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        assert isinstance(study.kernel, DirectKernel)

    def test_step_runs_through_custom_kernel(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=3, proposal_id="p-1"),)],
        )
        evaluator = SequentialEvaluator[int, int]()
        kernel = RecordingKernel()
        study = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
            kernel=kernel,
        )
        state = optimizer.create_initial_state()

        observations, _ = study.step(state, batch_size=1)

        assert len(kernel.queries) == 1
        assert kernel.queries[0].proposals[0].proposal_id == "p-1"
        assert observations[0].proposal.proposal_id == "p-1"

    def test_step_propagates_run_method_kernel_hints_into_kernel_query(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = ContextAwareBatchQueueOptimizer(
            proposal_batches=[
                (
                    Proposal(candidate=3, proposal_id="p-1"),
                    Proposal(candidate=1, proposal_id="p-2"),
                ),
            ],
        )
        evaluator = SequentialEvaluator[int, int]()
        kernel = RecordingKernel()
        study = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
            kernel=kernel,
        )

        _, _ = study.step(optimizer.create_initial_state(), batch_size=2)

        assert len(kernel.queries) == 1
        contexts = kernel.queries[0].proposal_kernel_hints
        assert contexts is not None
        assert contexts is not None
        typed_contexts = tuple(
            context
            for context in contexts
            if isinstance(context, ProposalLocalSearchContext)
        )
        assert len(typed_contexts) == len(contexts)
        assert tuple(context.local_budget for context in typed_contexts) == (1, 2)

    def test_step_runs_ask_evaluate_tell_once(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=3, proposal_id="p-1"),)],
        )
        evaluator = SequentialEvaluator[int, int]()
        study: ScalarBatchStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )
        state = optimizer.create_initial_state()

        observations, next_state = study.step(state, batch_size=1)

        assert next_state.ask_history == (1,)
        assert len(next_state.tell_history) == 1
        assert observations == next_state.tell_history[0]
        assert observations[0].proposal.candidate == 3
        assert observations[0].candidate == 3
        assert observations[0].value == 9.0
        assert observations[0].score == 9.0

    def test_direct_step_reuses_request_batch_for_validation(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        build_call_count = 0
        original_builder = build_evaluation_requests

        def counting_builder(
            proposals: tuple[Proposal[int], ...],
            *,
            proposal_evaluation_specs: (
                tuple[ProposalEvaluationSpec | None, ...] | None
            ),
        ) -> tuple[EvaluationRequest[int], ...]:
            nonlocal build_call_count
            build_call_count += 1
            return original_builder(
                proposals,
                proposal_evaluation_specs=proposal_evaluation_specs,
            )

        monkeypatch.setattr(
            "variopt.study.execution.build_evaluation_requests",
            counting_builder,
        )
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=3, proposal_id="p-1"),)],
        )
        evaluator = SequentialEvaluator[int, int]()
        study: ScalarBatchStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        _ = study.step(optimizer.create_initial_state(), batch_size=1)

        assert build_call_count == 1

    def test_transformed_kernel_step_does_not_reuse_unrelated_request_batch(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        build_call_count = 0
        original_builder = build_evaluation_requests

        def counting_builder(
            proposals: tuple[Proposal[int], ...],
            *,
            proposal_evaluation_specs: (
                tuple[ProposalEvaluationSpec | None, ...] | None
            ),
        ) -> tuple[EvaluationRequest[int], ...]:
            nonlocal build_call_count
            build_call_count += 1
            return original_builder(
                proposals,
                proposal_evaluation_specs=proposal_evaluation_specs,
            )

        monkeypatch.setattr(
            "variopt.study.execution.build_evaluation_requests",
            counting_builder,
        )
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=3, proposal_id="p-1"),)],
        )
        evaluator = SequentialEvaluator[int, int]()
        study: ScalarBatchStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
            kernel=DecrementKernel(),
        )

        observations, _ = study.step(optimizer.create_initial_state(), batch_size=1)

        assert observations[0].proposal.candidate == 3
        assert observations[0].candidate == 2
        assert build_call_count == 2

    def test_repeated_kernel_subquery_is_not_retained_in_request_cache(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        build_call_count = 0
        original_builder = build_evaluation_requests

        def counting_builder(
            proposals: tuple[Proposal[int], ...],
            *,
            proposal_evaluation_specs: (
                tuple[ProposalEvaluationSpec | None, ...] | None
            ),
        ) -> tuple[EvaluationRequest[int], ...]:
            nonlocal build_call_count
            build_call_count += 1
            return original_builder(
                proposals,
                proposal_evaluation_specs=proposal_evaluation_specs,
            )

        monkeypatch.setattr(
            "variopt.study.execution.build_evaluation_requests",
            counting_builder,
        )
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=3, proposal_id="p-1"),)],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
            kernel=RepeatingSubqueryKernel(),
        )

        observations, _ = study.step(optimizer.create_initial_state(), batch_size=1)

        assert observations[0].proposal.candidate == 3
        assert observations[0].candidate == 2
        assert build_call_count == 3

    def test_evaluate_attempts_sync_uses_supplied_requests_without_rebuilding(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def reject_builder(
            proposals: tuple[Proposal[int], ...],
            *,
            proposal_evaluation_specs: (
                tuple[ProposalEvaluationSpec | None, ...] | None
            ),
        ) -> tuple[EvaluationRequest[int], ...]:
            _ = proposals
            _ = proposal_evaluation_specs
            raise AssertionError("requests should be supplied by the caller")

        monkeypatch.setattr(
            "variopt.study.execution.build_evaluation_requests",
            reject_builder,
        )
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        evaluator = SequentialEvaluator[int, int]()
        proposals = (Proposal(candidate=3, proposal_id="p-1"),)
        requests = build_evaluation_requests(
            proposals,
            proposal_evaluation_specs=None,
        )
        query = ProposalBatchQuery(
            problem=problem,
            proposals=proposals,
            execution_resources=evaluator.execution_resources(),
        )

        attempts = evaluate_attempts_sync(
            query,
            attempt_evaluator=evaluator,
            requests=requests,
        )
        success = attempts.successes[0]

        assert success.request is requests[0]
        assert success.candidate == 3
        assert type(success.payload) is ObservationPayload
        assert success.payload.value == 9.0

    def test_sync_execution_rejects_attempt_session_only_evaluator(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=3, proposal_id="p-1"),)],
        )
        evaluator = OutOfOrderAsyncEvaluator()
        study: ScalarBatchStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )
        state = optimizer.create_initial_state()

        with pytest.raises(
            TypeError,
            match="sync execution models require evaluator.evaluate_attempts",
        ):
            _ = study.step(state)

    def test_step_uses_problem_evaluation_protocol_basis(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            evaluation_protocol=ShiftedObservationProtocol(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=4, proposal_id="p-1"),)],
        )
        evaluator = SequentialEvaluator[int, int]()
        study: ScalarBatchStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        observations, _ = study.step(optimizer.create_initial_state(), batch_size=1)

        assert len(observations) == 1
        assert observations[0].proposal.candidate == 4
        assert observations[0].candidate == 4
        assert observations[0].value == 9.0
        assert observations[0].score == 9.0

    def test_step_supports_non_scalar_evaluation_records(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            evaluation_protocol=LabelProtocol(),
        )
        optimizer = LabelBatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=4, proposal_id="p-1"),)],
        )
        evaluator = SequentialEvaluator[int, int, LabelRecord]()
        study: LabelStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        records, next_state = study.step(optimizer.create_initial_state(), batch_size=1)

        assert len(records) == 1
        assert records[0].proposal.candidate == 4
        assert records[0].candidate == 4
        assert records[0].label == "parity:0"
        assert next_state.tell_history == ((records[0],),)

    def test_optimize_rejects_non_scalar_evaluation_records(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            evaluation_protocol=LabelProtocol(),
        )
        optimizer = LabelBatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=3, proposal_id="p-1"),)],
        )
        evaluator = SequentialEvaluator[int, int, LabelRecord]()
        study: LabelStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        with pytest.raises(TypeError):
            _ = study.optimize(max_evaluations=1)

    def test_run_returns_terminal_report_for_non_scalar_evaluation_records(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            evaluation_protocol=LabelProtocol(),
        )
        optimizer = LabelBatchQueueOptimizer(
            proposal_batches=[
                (Proposal(candidate=3, proposal_id="p-1"),),
                (Proposal(candidate=4, proposal_id="p-2"),),
            ],
        )
        evaluator = SequentialEvaluator[int, int, LabelRecord]()
        study: LabelStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        report, final_state = study.run(max_evaluations=2)

        assert isinstance(report, RunReport)
        assert report.evaluation_count == 2
        assert len(report.records) == 2
        assert tuple(record.label for record in report.records) == (
            "parity:1",
            "parity:0",
        )
        assert len(report.trace.events) == 2
        assert all(event.value is None for event in report.trace.events)
        assert final_state.tell_history == (
            tuple(report.records[:1]),
            tuple(report.records[1:]),
        )

    def test_optimize_returns_terminal_run_result(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[
                (
                    Proposal(candidate=4, proposal_id="p-1"),
                    Proposal(candidate=2, proposal_id="p-2"),
                ),
                (Proposal(candidate=1, proposal_id="p-3"),),
            ],
        )
        evaluator = SequentialEvaluator[int, int]()
        study: ScalarBatchStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        result, _ = study.optimize(max_evaluations=3, batch_size=2)

        assert len(result.observations) == 3
        assert result.evaluation_count == 3
        assert result.best_observation is not None
        assert result.best_observation is not None
        assert result.best_observation.candidate == 1
        assert result.best_observation.value == 1.0
        assert result.best_observation.score == 1.0
        assert len(result.trace.events) == 2
        assert result.refinements == ()

    def test_optimize_uses_direct_scalar_sequential_fast_path(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def fail_evaluate_step(*args: object, **kwargs: object) -> object:
            _ = args, kwargs
            raise AssertionError("generic evaluate_step should not be called")

        monkeypatch.setattr(
            "variopt.study.execution.evaluate_step",
            fail_evaluate_step,
        )
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[
                (
                    Proposal(candidate=4, proposal_id="p-1"),
                    Proposal(candidate=2, proposal_id="p-2"),
                ),
                (Proposal(candidate=1, proposal_id="p-3"),),
            ],
        )
        evaluator = SequentialEvaluator[int, int]()
        study: ScalarBatchStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        result, final_state = study.optimize(max_evaluations=3, batch_size=2)

        assert tuple(
            observation.proposal.proposal_id for observation in result.observations
        ) == (
            "p-1",
            "p-2",
            "p-3",
        )
        assert tuple(observation.value for observation in result.observations) == (
            16.0,
            4.0,
            1.0,
        )
        assert result.evaluation_count == 3
        assert result.best_observation is not None
        assert result.best_observation.proposal.proposal_id == "p-3"
        assert tuple(event.value for event in result.trace.events) == (4.0, 1.0)
        assert final_state.ask_history == (2, 1)
        assert tuple(
            tuple(observation.proposal.proposal_id for observation in batch)
            for batch in final_state.tell_history
        ) == (("p-1", "p-2"), ("p-3",))

    def test_optimize_fuses_exact_csa_success_record_assimilation(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def fail_tell_attempts(
            self: CSAOptimizer[int, int],
            state: CSAEngineState[int],
            attempts: EvaluationAttemptBatch[int, Observation[int]],
        ) -> CSAEngineState[int]:
            _ = self, state, attempts
            raise AssertionError("exact CSA success path should call tell directly")

        monkeypatch.setattr(CSAOptimizer, "tell_attempts", fail_tell_attempts)
        space = IntegerSpace(low=0, high=10)
        optimizer = CSAOptimizer.from_space_defaults(
            space=space,
            bank_capacity=4,
            random_state=0,
        )
        study = Study(
            problem=Problem(space=space, objective=SquareObjective()),
            run_method=optimizer,
            evaluator=SequentialEvaluator[int, int](),
        )

        result, _ = study.optimize(max_evaluations=4, batch_size=2)

        assert result.evaluation_count == 4
        assert len(result.successes) == 4

    @pytest.mark.parametrize("batch_size", [1, 3])
    def test_exact_csa_fused_success_path_matches_generic_assimilation(
        self,
        batch_size: int,
    ) -> None:
        space = IntegerSpace(low=0, high=10)
        direct_optimizer = CSAOptimizer.from_space_defaults(
            space=space,
            bank_capacity=4,
            random_state=17,
        )
        generic_optimizer = CSAOptimizer.from_space_defaults(
            space=space,
            bank_capacity=4,
            random_state=17,
        )
        problem = Problem(space=space, objective=SquareObjective())
        direct_study = Study(
            problem=problem,
            run_method=direct_optimizer,
            evaluator=SequentialEvaluator[int, int](),
        )
        generic_study = Study(
            problem=problem,
            run_method=generic_optimizer,
            evaluator=SequentialEvaluator[int, int](),
        )

        direct_result, direct_state = direct_study.optimize(
            max_evaluations=11,
            batch_size=batch_size,
        )
        generic_report, generic_state = generic_study.run(
            max_evaluations=11,
            batch_size=batch_size,
        )
        generic_result = materialize_scalar_run_result(
            generic_report,
            candidate_equal=space.candidates_equal,
        )

        assert direct_result == generic_result
        assert direct_state == generic_state

    def test_csa_subclass_preserves_attempt_aware_assimilation(self) -> None:
        seen_attempt_counts: list[int] = []

        class AttemptAwareCSAOptimizer(CSAOptimizer[int, int]):
            @override
            def tell_attempts(
                self,
                state: CSAEngineState[int],
                attempts: EvaluationAttemptBatch[
                    TestOutcomeCandidateT,
                    Observation[int],
                ],
            ) -> CSAEngineState[int]:
                seen_attempt_counts.append(attempts.attempt_count)
                return super().tell_attempts(state, attempts)

        space = IntegerSpace(low=0, high=10)
        base_optimizer = CSAOptimizer.from_space_defaults(
            space=space,
            bank_capacity=4,
            random_state=0,
        )
        optimizer = AttemptAwareCSAOptimizer(
            space=base_optimizer.space,
            diversity_metric=base_optimizer.diversity_metric,
            bank_capacity=base_optimizer.bank_capacity,
            random_state=base_optimizer.random_state,
            profile=base_optimizer.profile,
            sampler=base_optimizer.sampler,
        )
        study = Study(
            problem=Problem(space=space, objective=SquareObjective()),
            run_method=optimizer,
            evaluator=SequentialEvaluator[int, int](),
        )

        result, _ = study.optimize(max_evaluations=4, batch_size=2)

        assert result.evaluation_count == 4
        assert seen_attempt_counts == [2, 2]

    def test_exact_csa_failure_batch_preserves_attempt_assimilation(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        seen_attempt_counts: list[int] = []
        original_tell_attempts = CSAOptimizer.tell_attempts

        def record_tell_attempts(
            self: CSAOptimizer[int, int],
            state: CSAEngineState[int],
            attempts: EvaluationAttemptBatch[
                TestOutcomeCandidateT,
                Observation[int],
            ],
        ) -> CSAEngineState[int]:
            seen_attempt_counts.append(attempts.attempt_count)
            return original_tell_attempts(self, state, attempts)

        class AlwaysFailingObjective(Objective[int]):
            @override
            def evaluate(self, candidate: int) -> float:
                raise ValueError(f"cannot evaluate {candidate}")

        monkeypatch.setattr(CSAOptimizer, "tell_attempts", record_tell_attempts)
        space = IntegerSpace(low=0, high=10)
        optimizer = CSAOptimizer.from_space_defaults(
            space=space,
            bank_capacity=4,
            random_state=0,
        )
        study = Study(
            problem=Problem(space=space, objective=AlwaysFailingObjective()),
            run_method=optimizer,
            evaluator=SequentialEvaluator[int, int](),
        )

        result, _ = study.optimize(max_evaluations=2, batch_size=2)

        assert result.successes == ()
        assert len(result.failures) == 2
        assert seen_attempt_counts == [2]

    def test_exact_csa_tell_failure_materializes_partial_report(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def fail_tell(
            self: CSAOptimizer[int, int],
            state: CSAEngineState[int],
            observations: Sequence[Observation[int]],
        ) -> CSAEngineState[int]:
            _ = self, state, observations
            raise RuntimeError("forced exact CSA tell failure")

        monkeypatch.setattr(CSAOptimizer, "tell", fail_tell)
        space = IntegerSpace(low=0, high=10)
        optimizer = CSAOptimizer.from_space_defaults(
            space=space,
            bank_capacity=4,
            random_state=0,
        )
        study = Study(
            problem=Problem(space=space, objective=SquareObjective()),
            run_method=optimizer,
            evaluator=SequentialEvaluator[int, int](),
        )

        with pytest.raises(RunExecutionFailed) as exc_info:
            _ = study.optimize(max_evaluations=2, batch_size=2)

        exception = exc_info.value
        assert str(exception.cause) == "forced exact CSA tell failure"
        assert len(exception.partial_report.successes) == 2
        assert all(
            type(success.payload) is Observation
            for success in exception.partial_report.successes
        )
        assert exception.partial_report.evaluation_count == 2

    def test_optimize_uses_custom_materializer_instead_of_fast_path(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[
                (
                    Proposal(candidate=4, proposal_id="p-1"),
                    Proposal(candidate=2, proposal_id="p-2"),
                ),
            ],
        )
        evaluator = SequentialEvaluator[int, int]()
        materializer = CountingObservationMaterializer()
        study: ScalarBatchStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
            attempt_materializer=materializer,
        )

        result, final_state = study.optimize(max_evaluations=2, batch_size=2)

        assert materializer.calls == 1
        assert tuple(observation.candidate for observation in result.observations) == (
            4,
            2,
        )
        assert tuple(
            tuple(type(record) is Observation for record in batch)
            for batch in final_state.tell_history
        ) == ((True, True),)

    def test_optimize_uses_custom_materialized_records_for_result(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[
                (
                    Proposal(candidate=4, proposal_id="p-1"),
                    Proposal(candidate=2, proposal_id="p-2"),
                ),
            ],
        )
        evaluator = SequentialEvaluator[int, int]()
        materializer = CountingObservationMaterializer(value_offset=100.0)
        study: ScalarBatchStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
            attempt_materializer=materializer,
        )

        result, final_state = study.optimize(max_evaluations=2, batch_size=2)

        assert materializer.calls == 1
        assert tuple(observation.value for observation in result.observations) == (
            116.0,
            104.0,
        )
        assert tuple(
            tuple(record.value for record in batch)
            for batch in final_state.tell_history
        ) == ((116.0, 104.0),)

    def test_optimize_fast_path_preserves_outcome_aware_tell_hook(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = OutcomeAwareBatchQueueOptimizer(
            proposal_batches=[
                (
                    Proposal(candidate=4, proposal_id="p-1"),
                    Proposal(candidate=2, proposal_id="p-2"),
                ),
            ],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(problem=problem, run_method=optimizer, evaluator=evaluator)

        result, _ = study.optimize(max_evaluations=2, batch_size=2)

        assert tuple(observation.candidate for observation in result.observations) == (
            4,
            2,
        )
        assert optimizer.seen_changed_leaf_paths == (None, None)

    def test_optimize_fast_path_carries_result_candidate_equality(self) -> None:
        problem = Problem(
            space=SpaceOwnedEqualitySpace(),
            objective=SpaceOwnedEqualityObjective(),
        )
        optimizer = SpaceOwnedEqualityOptimizer()
        evaluator = SequentialEvaluator[
            int | SpaceOwnedEqualityCandidate,
            SpaceOwnedEqualityCandidate,
        ]()
        study = Study(problem=problem, run_method=optimizer, evaluator=evaluator)

        result, _ = study.optimize(max_evaluations=1)
        refinement = CandidateRefinement(
            source_candidate=SpaceOwnedEqualityCandidate(99),
            refined_candidate=SpaceOwnedEqualityCandidate(2),
            changed_leaf_paths=((),),
        )

        updated_result = replace(result, refinements=(refinement,))

        assert result.refinements == ()
        assert updated_result.refinements == (refinement,)

    def test_optimize_keeps_request_aware_scalar_protocol_on_generic_path(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            evaluation_protocol=ShiftedObservationProtocol(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=4, proposal_id="p-1"),)],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(problem=problem, run_method=optimizer, evaluator=evaluator)

        result, _ = study.optimize(max_evaluations=1)

        assert problem.direct_objective is None
        assert result.observations[0].proposal.proposal_id == "p-1"
        assert result.observations[0].candidate == 4

    def test_optimize_keeps_request_overriding_objective_on_generic_path(self) -> None:
        spec = LocalProposalEvaluationSpec()
        objective = RequestAwareObjective()
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=objective,
        )
        optimizer = StaticProposalSpecOptimizer(
            proposal_batches=[(Proposal(candidate=4, proposal_id="p-1"),)],
            proposal_evaluation_specs=(spec,),
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(problem=problem, run_method=optimizer, evaluator=evaluator)

        result, _ = study.optimize(max_evaluations=1)

        assert result.observations[0].request.proposal_evaluation_spec is spec
        assert result.observations[0].value == 104.0
        assert objective.request_evaluation_count == 1
        assert objective.direct_evaluation_count == 0

    def test_optimize_fast_path_validates_candidates_before_objective(self) -> None:
        objective = CountingObjective()
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=objective,
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=99, proposal_id="p-1"),)],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(problem=problem, run_method=optimizer, evaluator=evaluator)

        try:
            _ = study.optimize(max_evaluations=1)
        except RuntimeError as raw_exception:
            assert isinstance(raw_exception, BatchQueueRunFailure)
            exception: BatchQueueRunFailure = raw_exception
            assert type(raw_exception) is RunExecutionFailed
        else:
            pytest.fail("expected invalid candidate hard failure")

        assert isinstance(exception.cause, ValueError)
        assert exception.partial_report.records == ()
        assert exception.partial_report.failures == ()
        assert exception.partial_report.evaluation_count == 1
        assert objective.evaluation_count == 0

    def test_optimize_fast_path_preserves_proposal_evaluation_specs(self) -> None:
        spec = LocalProposalEvaluationSpec()
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = StaticProposalSpecOptimizer(
            proposal_batches=[(Proposal(candidate=4, proposal_id="p-1"),)],
            proposal_evaluation_specs=(spec,),
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(problem=problem, run_method=optimizer, evaluator=evaluator)

        result, _ = study.optimize(max_evaluations=1)

        assert result.observations[0].request.proposal_evaluation_spec is spec

    def test_optimize_fast_path_rejects_misaligned_proposal_specs(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        spec_optimizer = StaticProposalSpecOptimizer(
            proposal_batches=[(Proposal(candidate=4, proposal_id="p-1"),)],
            proposal_evaluation_specs=(LocalProposalEvaluationSpec(), None),
        )
        evaluator = SequentialEvaluator[int, int]()

        try:
            _ = Study(
                problem=problem,
                run_method=spec_optimizer,
                evaluator=evaluator,
            ).optimize(max_evaluations=1)
        except RuntimeError as raw_exception:
            assert type(raw_exception) is RunExecutionFailed
            assert isinstance(raw_exception, BatchQueueRunFailure)
            assert isinstance(raw_exception.cause, ValueError)
            assert "proposal_evaluation_specs" in str(raw_exception.cause)
        else:
            pytest.fail("expected proposal_evaluation_specs hard failure")

    def test_optimize_fast_path_skips_unobservable_kernel_hints(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        hint_optimizer = StaticKernelHintOptimizer(
            proposal_batches=[(Proposal(candidate=4, proposal_id="p-1"),)],
            proposal_kernel_hints=(ProposalLocalSearchContext(), None),
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(
            problem=problem,
            run_method=hint_optimizer,
            evaluator=evaluator,
        )

        result, _ = study.optimize(
            max_evaluations=1,
            stop_at_checkpoint_boundary=True,
        )

        assert tuple(
            observation.proposal.proposal_id for observation in result.observations
        ) == ("p-1",)

        try:
            _ = study.run(max_evaluations=1)
        except RuntimeError as raw_exception:
            assert type(raw_exception) is RunExecutionFailed
            assert isinstance(raw_exception, BatchQueueRunFailure)
            assert isinstance(raw_exception.cause, ValueError)
            assert "proposal_kernel_hints" in str(raw_exception.cause)
        else:
            pytest.fail("expected proposal_kernel_hints hard failure")

    @pytest.mark.parametrize("batch_size", [1, 2, 3])
    @pytest.mark.parametrize("count_evaluation_cost", [False, True])
    def test_optimize_fast_path_matches_generic_checkpoint_recovery(
        self,
        batch_size: int,
        count_evaluation_cost: bool,
    ) -> None:
        proposal_batches = [
            tuple(
                Proposal(
                    candidate=batch_index * batch_size + offset,
                    proposal_id=f"p-{batch_index}-{offset}",
                )
                for offset in range(batch_size)
            )
            for batch_index in range(3)
        ]
        problem = Problem(
            space=IntegerSpace(low=0, high=20),
            objective=SquareObjective(),
        )
        direct_optimizer = TwoStepCheckpointBatchQueueOptimizer(proposal_batches)
        generic_optimizer = TwoStepCheckpointBatchQueueOptimizer(proposal_batches)
        evaluator = SequentialEvaluator[int, int]()
        direct_study = Study(
            problem=problem,
            run_method=direct_optimizer,
            evaluator=evaluator,
        )
        generic_study = Study(
            problem=problem,
            run_method=generic_optimizer,
            evaluator=evaluator,
        )

        direct_result, direct_state = direct_study.optimize(
            max_evaluations=3 * batch_size,
            batch_size=batch_size,
            count_evaluation_cost=count_evaluation_cost,
            stop_at_checkpoint_boundary=True,
        )
        generic_report, generic_state = generic_study.run(
            max_evaluations=3 * batch_size,
            batch_size=batch_size,
            count_evaluation_cost=count_evaluation_cost,
            stop_at_checkpoint_boundary=True,
        )

        assert direct_result.observations == generic_report.records
        assert direct_result.failures == generic_report.failures
        assert direct_result.evaluation_count == generic_report.evaluation_count
        assert direct_result.trace == generic_report.trace
        assert direct_state == generic_state
        assert len(direct_result.observations) == 2 * batch_size

    @pytest.mark.parametrize("count_evaluation_cost", [False, True])
    def test_optimize_fast_path_matches_generic_checkpoint_rollback(
        self,
        count_evaluation_cost: bool,
    ) -> None:
        proposal_batches: list[tuple[Proposal[int], ...]] = [
            (Proposal(candidate=2, proposal_id="p-1"),),
            (Proposal(candidate=3, proposal_id="p-2"),),
        ]
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        direct_optimizer = TwoStepCheckpointBatchQueueOptimizer(proposal_batches)
        generic_optimizer = TwoStepCheckpointBatchQueueOptimizer(proposal_batches)
        evaluator = SequentialEvaluator[int, int]()
        direct_study = Study(
            problem=problem,
            run_method=direct_optimizer,
            evaluator=evaluator,
        )
        generic_study = Study(
            problem=problem,
            run_method=generic_optimizer,
            evaluator=evaluator,
        )

        direct_result, direct_state = direct_study.optimize(
            max_evaluations=1,
            count_evaluation_cost=count_evaluation_cost,
            stop_at_checkpoint_boundary=True,
        )
        generic_report, generic_state = generic_study.run(
            max_evaluations=1,
            count_evaluation_cost=count_evaluation_cost,
            stop_at_checkpoint_boundary=True,
        )

        assert direct_result.observations == generic_report.records == ()
        assert direct_result.failures == generic_report.failures == ()
        assert direct_result.evaluation_count == generic_report.evaluation_count == 0
        assert direct_result.trace == generic_report.trace
        assert direct_state == generic_state == direct_optimizer.create_initial_state()

    def test_optimize_fast_path_checkpoint_resume_matches_continuation(self) -> None:
        proposal_batches: list[tuple[Proposal[int], ...]] = [
            (Proposal(candidate=index, proposal_id=f"p-{index}"),)
            for index in range(1, 5)
        ]
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        continuous_optimizer = TwoStepCheckpointBatchQueueOptimizer(proposal_batches)
        continuous_study = Study(
            problem=problem,
            run_method=continuous_optimizer,
            evaluator=SequentialEvaluator[int, int](),
        )

        _, checkpoint_state = continuous_study.optimize(
            max_evaluations=4,
            stop_at_checkpoint_boundary=True,
        )
        restored_state = pickle.loads(pickle.dumps(checkpoint_state))
        continuous_result, continuous_state = continuous_study.optimize(
            max_evaluations=4,
            initial_state=checkpoint_state,
            stop_at_checkpoint_boundary=True,
        )

        resumed_optimizer = TwoStepCheckpointBatchQueueOptimizer(proposal_batches)
        resumed_study = Study(
            problem=problem,
            run_method=resumed_optimizer,
            evaluator=SequentialEvaluator[int, int](),
        )
        resumed_result, resumed_state = resumed_study.optimize(
            max_evaluations=4,
            initial_state=restored_state,
            stop_at_checkpoint_boundary=True,
        )

        assert resumed_result == continuous_result
        assert resumed_state == continuous_state

    def test_optimize_fast_path_checkpoint_failure_exposes_safe_projection(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = TellFailingFailureRecordingBatchQueueOptimizer(
            proposal_batches=[
                (Proposal(candidate=2, proposal_id="p-safe"),),
                (Proposal(candidate=3, proposal_id="p-fail"),),
            ],
            fail_on_tell_call=2,
        )
        study: FailureRecordingStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=SequentialEvaluator[int, int](),
        )

        try:
            _ = study.optimize(
                max_evaluations=2,
                stop_at_checkpoint_boundary=True,
            )
        except RuntimeError as raw_exception:
            assert isinstance(raw_exception, FailureRecordingRunFailure)
            exception: FailureRecordingRunFailure = raw_exception
            assert type(raw_exception) is RunExecutionFailed
        else:
            pytest.fail("expected fast-path tell failure")

        checkpoint_report = exception.checkpoint_safe_report
        checkpoint_state = exception.checkpoint_safe_state
        assert checkpoint_report is not None
        assert checkpoint_state is not None
        assert tuple(
            record.proposal.proposal_id for record in checkpoint_report.records
        ) == ("p-safe",)
        assert checkpoint_report.evaluation_count == 1
        assert checkpoint_state.tell_history == ((checkpoint_report.records[0],),)

    def test_optimize_fast_path_rejects_unreachable_checkpoint_boundary(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = UnsafeCheckpointBatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=2, proposal_id="p-1"),)],
        )
        study = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=SequentialEvaluator[int, int](),
        )

        with pytest.raises(
            RuntimeError,
            match="did not reach a checkpoint-safe state",
        ):
            _ = study.optimize(
                max_evaluations=0,
                stop_at_checkpoint_boundary=True,
            )

    def test_optimize_fast_path_preserves_budget_boundaries(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=4, proposal_id="p-1"),)],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(problem=problem, run_method=optimizer, evaluator=evaluator)

        result, final_state = study.optimize(max_evaluations=0)

        assert result.evaluation_count == 0
        assert result.observations == ()
        assert result.trace.events == ()
        assert final_state.ask_history == ()
        with pytest.raises(ValueError, match="batch_size"):
            _ = study.optimize(
                max_evaluations=1,
                batch_size=2,
                execution_model=SEQUENTIAL_EXECUTION_MODEL,
            )

    def test_callable_objective_remains_eligible_for_the_scalar_fast_path(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=square_objective_value,
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=4, proposal_id="p-1"),)],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(problem=problem, run_method=optimizer, evaluator=evaluator)

        result, _ = study.optimize(
            max_evaluations=1,
            execution_model=SEQUENTIAL_EXECUTION_MODEL,
        )

        assert result.evaluation_count == 1
        assert result.best_observation is not None
        assert result.best_observation.candidate == 4
        assert result.best_observation.value == 16.0
        assert _supports_direct_scalar_sequential_path(
            study,
            execution_model=SEQUENTIAL_EXECUTION_MODEL,
        )

    def test_run_returns_terminal_run_report_for_scalar_observations(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[
                (
                    Proposal(candidate=4, proposal_id="p-1"),
                    Proposal(candidate=2, proposal_id="p-2"),
                ),
                (Proposal(candidate=1, proposal_id="p-3"),),
            ],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(problem=problem, run_method=optimizer, evaluator=evaluator)

        report, _ = study.run(max_evaluations=3, batch_size=2)

        assert report.evaluation_count == 3
        assert len(report.records) == 3
        assert report.records[0].value == 16.0
        assert report.records[1].value == 4.0
        assert report.records[2].value == 1.0
        assert tuple(event.value for event in report.trace.events) == (4.0, 1.0)

    def test_run_buffers_trace_events_without_trace_append(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def reject_trace_append(_trace: Trace, _event: TraceEvent) -> Trace:
            raise AssertionError(
                "run should buffer trace events before materialization"
            )

        monkeypatch.setattr(Trace, "append", reject_trace_append)
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[
                (
                    Proposal(candidate=4, proposal_id="p-1"),
                    Proposal(candidate=2, proposal_id="p-2"),
                ),
                (Proposal(candidate=1, proposal_id="p-3"),),
            ],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(problem=problem, run_method=optimizer, evaluator=evaluator)

        report, _ = study.run(max_evaluations=3, batch_size=2)

        assert tuple(event.value for event in report.trace.events) == (4.0, 1.0)

    def test_run_preserves_record_aligned_refinement_metadata(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[
                (
                    Proposal(candidate=4, proposal_id="p-1"),
                    Proposal(candidate=2, proposal_id="p-2"),
                ),
                (Proposal(candidate=0, proposal_id="p-3"),),
            ],
        )
        evaluator = SequentialEvaluator[int, int]()
        study: ScalarBatchStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
            kernel=RefinementKernel(),
        )

        report, final_state = study.run(max_evaluations=3, batch_size=2)

        assert tuple(record.proposal.proposal_id for record in report.records) == (
            "p-1",
            "p-2",
            "p-3",
        )
        assert tuple(record.candidate for record in report.records) == (3, 1, 0)
        assert len(report.refinements) == 3
        first_refinement = report.refinements[0]
        second_refinement = report.refinements[1]
        assert first_refinement is not None
        assert second_refinement is not None
        assert first_refinement.source_candidate == 4
        assert first_refinement.refined_candidate == report.records[0].candidate
        assert second_refinement.source_candidate == 2
        assert second_refinement.refined_candidate == report.records[1].candidate
        assert report.refinements[2] is None
        assert final_state.tell_history == (
            tuple(report.records[:2]),
            tuple(report.records[2:]),
        )

    def test_run_materializes_refined_scalar_payloads_before_feedback(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=4, proposal_id="p-1"),)],
        )
        evaluator = SequentialEvaluator[int, int]()
        study: ScalarBatchStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
            kernel=PayloadRefinementKernel(),
        )

        report, final_state = study.run(max_evaluations=1, batch_size=1)

        assert tuple(record.candidate for record in report.records) == (3,)
        assert isinstance(report.records[0], Observation)
        assert final_state.tell_history == ((report.records[0],),)
        assert len(report.refinements) == 1
        refinement = report.refinements[0]
        assert refinement is not None
        assert refinement.source_candidate == 4
        assert refinement.refined_candidate == 3

    def test_run_records_sync_mixed_evaluation_failures(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=FailingCandidateObjective(failed_candidates=(5,)),
        )
        optimizer = FailureRecordingBatchQueueOptimizer(
            proposal_batches=[
                (
                    Proposal(candidate=2, proposal_id="p-1"),
                    Proposal(candidate=5, proposal_id="p-2"),
                    Proposal(candidate=1, proposal_id="p-3"),
                ),
            ],
        )
        evaluator = SequentialEvaluator[int, int]()
        study: FailureRecordingStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        report, final_state = study.run(max_evaluations=3, batch_size=3)

        assert tuple(record.proposal.proposal_id for record in report.records) == (
            "p-1",
            "p-3",
        )
        assert all(type(success.payload) is Observation for success in report.successes)
        assert tuple(failure.proposal_id for failure in report.failures) == ("p-2",)
        assert report.failures[0].exception.exception_type == "builtins.ValueError"
        assert report.evaluation_count == 3
        assert tuple(
            failure_proposal_id
            for failure_batch in final_state.failure_history
            for failure_proposal_id in failure_batch
        ) == ("p-2",)
        assert final_state.tell_history == ((report.records[0], report.records[1]),)
        assert report.trace.events[0].message == (
            "completed 3 attempt(s): 2 succeeded, 1 failed"
        )

    def test_run_with_joblib_evaluator_records_failures(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=FailingCandidateObjective(failed_candidates=(5,)),
        )
        optimizer = FailureRecordingBatchQueueOptimizer(
            proposal_batches=[
                (
                    Proposal(candidate=2, proposal_id="p-1"),
                    Proposal(candidate=5, proposal_id="p-2"),
                    Proposal(candidate=1, proposal_id="p-3"),
                ),
            ],
        )
        evaluator = JoblibEvaluator[int, int](backend="threading", n_jobs=2)
        study: FailureRecordingStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        report, final_state = study.run(max_evaluations=3, batch_size=3)

        assert tuple(record.proposal.proposal_id for record in report.records) == (
            "p-1",
            "p-3",
        )
        assert tuple(failure.proposal_id for failure in report.failures) == ("p-2",)
        assert final_state.failure_history == (("p-2",),)

    def test_run_tell_failure_preserves_mixed_attempts_in_partial_report(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=FailingCandidateObjective(failed_candidates=(5,)),
        )
        optimizer = TellFailingFailureRecordingBatchQueueOptimizer(
            proposal_batches=[
                (
                    Proposal(candidate=2, proposal_id="p-ok"),
                    Proposal(candidate=5, proposal_id="p-fail"),
                ),
            ],
        )
        evaluator = SequentialEvaluator[int, int]()
        study: FailureRecordingStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        try:
            _ = study.run(max_evaluations=2, batch_size=2)
        except RuntimeError as raw_exception:
            assert isinstance(raw_exception, FailureRecordingRunFailure)
            exception: FailureRecordingRunFailure = raw_exception
            assert type(raw_exception) is RunExecutionFailed
        else:
            pytest.fail("expected sync tell failure")

        assert isinstance(exception.cause, RuntimeError)
        assert str(exception.cause) == "forced sync tell failure"
        assert tuple(
            record.proposal.proposal_id for record in exception.partial_report.records
        ) == ("p-ok",)
        assert tuple(
            success.request.proposal.proposal_id
            for success in exception.partial_report.successes
        ) == ("p-ok",)
        assert tuple(
            failure.proposal_id for failure in exception.partial_report.failures
        ) == ("p-fail",)
        assert exception.partial_report.evaluation_count == 2
        assert exception.partial_state.ask_history == (2,)
        assert exception.partial_state.tell_history == ()
        assert exception.partial_state.failure_history == ()
        assert exception.partial_report.trace.events[-1].message == (
            "completed 2 attempt(s): 1 succeeded, 1 failed"
        )

    def test_run_tell_failure_preserves_prior_checkpoint_safe_report(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=FailingCandidateObjective(failed_candidates=(5,)),
        )
        optimizer = TellFailingFailureRecordingBatchQueueOptimizer(
            proposal_batches=[
                (Proposal(candidate=3, proposal_id="p-safe"),),
                (
                    Proposal(candidate=2, proposal_id="p-ok"),
                    Proposal(candidate=5, proposal_id="p-fail"),
                ),
            ],
            fail_on_tell_call=2,
        )
        evaluator = SequentialEvaluator[int, int]()
        study: FailureRecordingStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        try:
            _ = study.run(
                max_evaluations=3,
                batch_size=2,
                stop_at_checkpoint_boundary=True,
            )
        except RuntimeError as raw_exception:
            assert isinstance(raw_exception, FailureRecordingRunFailure)
            exception: FailureRecordingRunFailure = raw_exception
            assert type(raw_exception) is RunExecutionFailed
        else:
            pytest.fail("expected sync tell failure")

        assert tuple(
            record.proposal.proposal_id for record in exception.partial_report.records
        ) == ("p-safe", "p-ok")
        assert tuple(
            failure.proposal_id for failure in exception.partial_report.failures
        ) == ("p-fail",)
        assert exception.partial_report.evaluation_count == 3
        assert exception.partial_state.tell_history == (
            (exception.partial_report.records[0],),
        )
        assert exception.partial_state.failure_history == ((),)

        checkpoint_report = exception.checkpoint_safe_report
        checkpoint_state = exception.checkpoint_safe_state
        assert checkpoint_report is not None
        assert checkpoint_state is not None
        assert tuple(
            record.proposal.proposal_id for record in checkpoint_report.records
        ) == ("p-safe",)
        assert checkpoint_report.failures == ()
        assert checkpoint_report.evaluation_count == 1
        assert checkpoint_state.tell_history == ((checkpoint_report.records[0],),)
        assert checkpoint_state.failure_history == ((),)

    def test_run_tell_failure_preserves_failure_only_partial_report(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=FailingCandidateObjective(failed_candidates=(2, 5)),
        )
        optimizer = TellFailingFailureRecordingBatchQueueOptimizer(
            proposal_batches=[
                (
                    Proposal(candidate=2, proposal_id="p-first"),
                    Proposal(candidate=5, proposal_id="p-second"),
                ),
            ],
        )
        evaluator = SequentialEvaluator[int, int]()
        study: FailureRecordingStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        try:
            _ = study.run(
                max_evaluations=2,
                batch_size=2,
                count_evaluation_cost=False,
            )
        except RuntimeError as raw_exception:
            assert isinstance(raw_exception, FailureRecordingRunFailure)
            exception: FailureRecordingRunFailure = raw_exception
            assert type(raw_exception) is RunExecutionFailed
        else:
            pytest.fail("expected sync tell failure")

        assert exception.partial_report.records == ()
        assert exception.partial_report.successes == ()
        assert tuple(
            failure.proposal_id for failure in exception.partial_report.failures
        ) == ("p-first", "p-second")
        assert exception.partial_report.evaluation_count == 2
        assert exception.partial_state.ask_history == (2,)
        assert exception.partial_state.tell_history == ()
        assert exception.partial_state.failure_history == ()
        assert exception.partial_report.trace.events[-1].message == (
            "completed 2 attempt(s): 0 succeeded, 2 failed"
        )

    def test_run_hard_failure_carries_partial_and_checkpoint_safe_report(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[
                (Proposal(candidate=2, proposal_id="p-1"),),
                (Proposal(candidate=3, proposal_id="p-2"),),
            ],
        )
        evaluator = HardFailingEvaluator(fail_on_call=2)
        study: ScalarBatchStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        try:
            _ = study.run(
                max_evaluations=2,
                batch_size=1,
                stop_at_checkpoint_boundary=True,
            )
        except RuntimeError as raw_exception:
            assert isinstance(raw_exception, BatchQueueRunFailure)
            exception: BatchQueueRunFailure = raw_exception
            assert type(raw_exception) is RunExecutionFailed
        else:
            pytest.fail("expected hard evaluator failure")

        assert isinstance(exception.cause, RuntimeError)
        assert tuple(
            record.proposal.proposal_id for record in exception.partial_report.records
        ) == ("p-1",)
        assert all(
            type(success.payload) is Observation
            for success in exception.partial_report.successes
        )
        assert exception.partial_report.evaluation_count == 2
        assert exception.partial_state.tell_history == (
            (exception.partial_report.records[0],),
        )
        checkpoint_report = exception.checkpoint_safe_report
        checkpoint_state = exception.checkpoint_safe_state
        assert checkpoint_report is not None
        assert checkpoint_state is not None
        assert tuple(
            record.proposal.proposal_id for record in checkpoint_report.records
        ) == ("p-1",)
        assert all(
            type(success.payload) is Observation
            for success in checkpoint_report.successes
        )
        assert checkpoint_report.evaluation_count == 1
        assert checkpoint_state.tell_history == ((checkpoint_report.records[0],),)

    def test_run_checkpoint_safe_snapshots_do_not_materialize_trace_each_step(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=20),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[
                (Proposal(candidate=index, proposal_id=f"p-{index}"),)
                for index in range(5)
            ],
        )
        evaluator = SequentialEvaluator[int, int]()
        study: ScalarBatchStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )
        trace_counter = TraceFactoryCounter()
        monkeypatch.setattr(study_assimilation, "Trace", trace_counter)

        report, final_state = study.run(
            max_evaluations=5,
            batch_size=1,
            stop_at_checkpoint_boundary=True,
        )

        assert len(report.records) == 5
        assert final_state.tell_history[-1] == (report.records[-1],)
        assert len(trace_counter.calls) == 1
        assert len(trace_counter.calls[0]) == 5

    def test_run_hard_failure_before_safe_state_has_no_checkpoint_projection(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = UnsafeCheckpointBatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=2, proposal_id="p-1"),)],
        )
        evaluator = HardFailingEvaluator(fail_on_call=1)
        study: ScalarBatchStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        try:
            _ = study.run(
                max_evaluations=1,
                batch_size=1,
                stop_at_checkpoint_boundary=True,
            )
        except RuntimeError as raw_exception:
            assert isinstance(raw_exception, BatchQueueRunFailure)
            exception: BatchQueueRunFailure = raw_exception
            assert type(raw_exception) is RunExecutionFailed
        else:
            pytest.fail("expected hard evaluator failure")

        assert exception.partial_report.records == ()
        assert exception.partial_report.evaluation_count == 1
        assert exception.checkpoint_safe_report is None
        assert exception.checkpoint_safe_state is None

    @pytest.mark.parametrize("stop_at_checkpoint_boundary", [False, True])
    def test_run_hard_failure_reports_kernel_cost_under_attempt_slot_budget(
        self,
        *,
        stop_at_checkpoint_boundary: bool,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[
                (Proposal(candidate=2, proposal_id="p-1"),),
                (Proposal(candidate=3, proposal_id="p-2"),),
            ],
        )
        evaluator = HardFailingEvaluator(fail_on_call=3)
        study: ScalarBatchStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
            kernel=RepeatingSubqueryKernel(),
        )

        try:
            _ = study.run(
                max_evaluations=2,
                batch_size=1,
                count_evaluation_cost=False,
                stop_at_checkpoint_boundary=stop_at_checkpoint_boundary,
            )
        except RuntimeError as raw_exception:
            assert isinstance(raw_exception, BatchQueueRunFailure)
            exception: BatchQueueRunFailure = raw_exception
            assert type(raw_exception) is RunExecutionFailed
        else:
            pytest.fail("expected hard evaluator failure")

        assert str(exception.cause) == "hard evaluator failure 3"
        assert tuple(
            record.proposal.proposal_id for record in exception.partial_report.records
        ) == ("p-1",)
        assert exception.partial_report.successes[0].evaluation_count == 2
        assert exception.partial_report.evaluation_count == 2

        checkpoint_report = exception.checkpoint_safe_report
        if stop_at_checkpoint_boundary:
            assert checkpoint_report is not None
            assert checkpoint_report.evaluation_count == 2
        else:
            assert checkpoint_report is None

    def test_run_does_not_wrap_keyboard_interrupt(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=KeyboardInterruptObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=2, proposal_id="p-1"),)],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(problem=problem, run_method=optimizer, evaluator=evaluator)

        with pytest.raises(KeyboardInterrupt):
            _ = study.run(max_evaluations=1)

    def test_optimize_direct_scalar_fast_path_records_failures(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=FailingCandidateObjective(failed_candidates=(5,)),
        )
        optimizer = FailureRecordingBatchQueueOptimizer(
            proposal_batches=[
                (
                    Proposal(candidate=2, proposal_id="p-1"),
                    Proposal(candidate=5, proposal_id="p-2"),
                    Proposal(candidate=1, proposal_id="p-3"),
                ),
            ],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(problem=problem, run_method=optimizer, evaluator=evaluator)

        result, final_state = study.optimize(
            max_evaluations=3,
            batch_size=3,
            stop_at_checkpoint_boundary=True,
        )

        assert tuple(
            observation.proposal.proposal_id for observation in result.observations
        ) == ("p-1", "p-3")
        assert tuple(failure.proposal_id for failure in result.failures) == ("p-2",)
        assert result.evaluation_count == 3
        assert result.best_observation is not None
        assert result.best_observation.proposal.proposal_id == "p-3"
        assert tuple(
            failure_proposal_id
            for failure_batch in final_state.failure_history
            for failure_proposal_id in failure_batch
        ) == ("p-2",)

    def test_optimize_fast_path_tell_failure_preserves_mixed_partial_report(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=FailingCandidateObjective(failed_candidates=(5,)),
        )
        optimizer = TellFailingFailureRecordingBatchQueueOptimizer(
            proposal_batches=[
                (
                    Proposal(candidate=2, proposal_id="p-ok"),
                    Proposal(candidate=5, proposal_id="p-fail"),
                ),
            ],
        )
        evaluator = SequentialEvaluator[int, int]()
        study: FailureRecordingStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        try:
            _ = study.optimize(max_evaluations=2, batch_size=2)
        except RuntimeError as raw_exception:
            assert isinstance(raw_exception, FailureRecordingRunFailure)
            exception: FailureRecordingRunFailure = raw_exception
            assert type(raw_exception) is RunExecutionFailed
        else:
            pytest.fail("expected fast-path tell failure")

        assert isinstance(exception.cause, RuntimeError)
        assert str(exception.cause) == "forced sync tell failure"
        assert tuple(
            record.proposal.proposal_id for record in exception.partial_report.records
        ) == ("p-ok",)
        assert tuple(
            success.request.proposal.proposal_id
            for success in exception.partial_report.successes
        ) == ("p-ok",)
        assert tuple(
            failure.proposal_id for failure in exception.partial_report.failures
        ) == ("p-fail",)
        assert exception.partial_report.evaluation_count == 2
        assert exception.partial_state.ask_history == (2,)
        assert exception.partial_state.tell_history == ()
        assert exception.partial_state.failure_history == ()
        assert exception.partial_report.trace.events[-1].message == (
            "completed 2 attempt(s): 1 succeeded, 1 failed"
        )

    def test_optimize_fast_path_tell_failure_preserves_failure_only_partial_report(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=FailingCandidateObjective(failed_candidates=(2, 5)),
        )
        optimizer = TellFailingFailureRecordingBatchQueueOptimizer(
            proposal_batches=[
                (
                    Proposal(candidate=2, proposal_id="p-first"),
                    Proposal(candidate=5, proposal_id="p-second"),
                ),
            ],
        )
        evaluator = SequentialEvaluator[int, int]()
        study: FailureRecordingStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        try:
            _ = study.optimize(
                max_evaluations=2,
                batch_size=2,
                count_evaluation_cost=False,
            )
        except RuntimeError as raw_exception:
            assert isinstance(raw_exception, FailureRecordingRunFailure)
            exception: FailureRecordingRunFailure = raw_exception
            assert type(raw_exception) is RunExecutionFailed
        else:
            pytest.fail("expected fast-path tell failure")

        assert exception.partial_report.records == ()
        assert exception.partial_report.successes == ()
        assert tuple(
            failure.proposal_id for failure in exception.partial_report.failures
        ) == ("p-first", "p-second")
        assert exception.partial_report.evaluation_count == 2
        assert exception.partial_state.ask_history == (2,)
        assert exception.partial_state.tell_history == ()
        assert exception.partial_state.failure_history == ()
        assert exception.partial_report.trace.events[-1].message == (
            "completed 2 attempt(s): 0 succeeded, 2 failed"
        )

    def test_optimize_direct_scalar_fast_path_returns_failure_only_result(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=FailingCandidateObjective(failed_candidates=(2, 5)),
        )
        optimizer = FailureRecordingBatchQueueOptimizer(
            proposal_batches=[
                (
                    Proposal(candidate=2, proposal_id="p-1"),
                    Proposal(candidate=5, proposal_id="p-2"),
                ),
            ],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(problem=problem, run_method=optimizer, evaluator=evaluator)

        result, final_state = study.optimize(max_evaluations=2, batch_size=2)

        assert result.observations == ()
        assert result.best_observation is None
        assert tuple(failure.proposal_id for failure in result.failures) == (
            "p-1",
            "p-2",
        )
        assert final_state.tell_history == ((),)
        assert final_state.failure_history == (("p-1", "p-2"),)

    def test_optimize_fast_path_records_scalar_normalization_failures(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=NonFiniteObjective(),
        )
        optimizer = FailureRecordingBatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=2, proposal_id="p-nan"),)],
        )
        study: FailureRecordingStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=SequentialEvaluator[int, int](),
        )

        result, final_state = study.optimize(
            max_evaluations=1,
            stop_at_checkpoint_boundary=True,
        )

        assert result.observations == ()
        assert len(result.failures) == 1
        assert result.failures[0].exception.exception_type == "builtins.ValueError"
        assert result.evaluation_count == 1
        assert final_state.failure_history == (("p-nan",),)

    def test_run_keeps_no_refinement_report_allocation_light(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=4, proposal_id="p-1"),)],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(problem=problem, run_method=optimizer, evaluator=evaluator)

        report, _ = study.run(max_evaluations=1)

        assert report.refinements == ()

    def test_run_backfills_unrefined_history_when_late_refinement_appears(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[
                (Proposal(candidate=0, proposal_id="p-1"),),
                (Proposal(candidate=3, proposal_id="p-2"),),
            ],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
            kernel=RefinementKernel(),
        )

        report, _ = study.run(max_evaluations=2)

        assert len(report.refinements) == 2
        assert report.refinements[0] is None
        late_refinement = report.refinements[1]
        assert late_refinement is not None
        assert late_refinement.source_candidate == 3
        assert late_refinement.refined_candidate == report.records[1].candidate

    def test_run_rejects_refinement_when_evaluation_cost_overshoots_budget(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=4, proposal_id="p-1"),)],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
            kernel=ScoringKernel(),
        )

        with pytest.raises(EvaluationBudgetExhausted):
            _ = study.run(
                max_evaluations=3,
                count_evaluation_cost=True,
            )

    def test_run_returns_checkpoint_snapshot_when_evaluation_cost_exhausts_budget(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=4, proposal_id="p-1"),)],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
            kernel=ScoringKernel(),
        )

        report, final_state = study.run(
            max_evaluations=3,
            count_evaluation_cost=True,
            stop_at_checkpoint_boundary=True,
        )

        assert report.records == ()
        assert report.failures == ()
        assert report.evaluation_count == 0
        assert final_state == optimizer.create_initial_state()

    def test_optimize_returns_checkpoint_snapshot_when_evaluation_cost_exhausts_budget(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=4, proposal_id="p-1"),)],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
            kernel=ScoringKernel(),
        )

        result, final_state = study.optimize(
            max_evaluations=3,
            count_evaluation_cost=True,
            stop_at_checkpoint_boundary=True,
        )

        assert result.observations == ()
        assert result.failures == ()
        assert result.best_observation is None
        assert result.evaluation_count == 0
        assert final_state == optimizer.create_initial_state()

    def test_run_returns_latest_checkpoint_snapshot_when_later_step_exhausts_budget(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[
                (Proposal(candidate=2, proposal_id="p-1"),),
                (Proposal(candidate=4, proposal_id="p-2"),),
            ],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
            kernel=SequencedEvaluationCountKernel((1, 7)),
        )

        report, final_state = study.run(
            max_evaluations=3,
            count_evaluation_cost=True,
            stop_at_checkpoint_boundary=True,
        )

        assert tuple(record.proposal.proposal_id for record in report.records) == (
            "p-1",
        )
        assert report.evaluation_count == 1
        assert final_state.tell_history == ((report.records[0],),)

    def test_run_does_not_checkpoint_rollback_when_inner_cost_counting_is_disabled(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=4, proposal_id="p-1"),)],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
            kernel=ScoringKernel(),
        )

        report, final_state = study.run(
            max_evaluations=1,
            count_evaluation_cost=False,
            stop_at_checkpoint_boundary=True,
        )

        assert tuple(record.proposal.proposal_id for record in report.records) == (
            "p-1",
        )
        assert report.evaluation_count == 7
        assert len(final_state.tell_history) == 1

    def test_run_keeps_budget_exhaustion_when_no_checkpoint_snapshot_exists(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = UnsafeCheckpointBatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=4, proposal_id="p-1"),)],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
            kernel=ScoringKernel(),
        )

        with pytest.raises(EvaluationBudgetExhausted):
            _ = study.run(
                max_evaluations=3,
                count_evaluation_cost=True,
                stop_at_checkpoint_boundary=True,
            )

    def test_run_uses_space_candidate_equality_for_report_refinements(self) -> None:
        problem = Problem(
            space=SpaceOwnedEqualitySpace(),
            objective=SpaceOwnedEqualityObjective(),
        )
        optimizer = SpaceOwnedEqualityOptimizer()
        evaluator = SequentialEvaluator[
            int | SpaceOwnedEqualityCandidate,
            SpaceOwnedEqualityCandidate,
        ]()
        study: SpaceOwnedEqualityStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
            kernel=SpaceOwnedEqualityRefinementKernel(),
        )

        report, _ = study.run(max_evaluations=1)

        assert len(report.refinements) == 1
        refinement = report.refinements[0]
        assert refinement is not None
        assert (
            refinement.refined_candidate.stable_id
            == report.records[0].candidate.stable_id
        )

    def test_study_kernel_makes_local_optimization_visible(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=4, proposal_id="p-1"),)],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
            kernel=DecrementKernel(),
        )

        observations, _ = study.step(optimizer.create_initial_state(), batch_size=1)

        assert len(observations) == 1
        assert observations[0].proposal.candidate == 4
        assert observations[0].candidate == 3
        assert observations[0].value == 9.0
        assert observations[0].score == 9.0

    def test_study_kernel_can_supply_precomputed_objective_value_and_cost(self) -> None:
        objective = CountingObjective()
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=objective,
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=4, proposal_id="p-1"),)],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
            kernel=ScoringKernel(),
        )

        result, final_state = study.optimize(
            max_evaluations=7,
        )

        assert objective.evaluation_count == 0
        assert result.evaluation_count == 7
        assert len(result.observations) == 1
        assert result.observations[0].proposal.candidate == 4
        assert result.observations[0].candidate == 2
        assert result.observations[0].value == 4.0
        assert result.observations[0].score == 4.0
        assert len(result.refinements) == 1
        refinement = result.refinements[0]
        assert refinement is not None
        assert refinement.source_candidate == 4
        assert refinement.refined_candidate == 2
        assert len(final_state.tell_history) == 1

    def test_optimize_uses_space_candidate_equality_for_result_refinements(
        self,
    ) -> None:
        problem = Problem(
            space=SpaceOwnedEqualitySpace(),
            objective=SpaceOwnedEqualityObjective(),
        )
        optimizer = SpaceOwnedEqualityOptimizer()
        evaluator = SequentialEvaluator[
            int | SpaceOwnedEqualityCandidate,
            SpaceOwnedEqualityCandidate,
        ]()
        study = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
            kernel=SpaceOwnedEqualityRefinementKernel(),
        )

        result, _ = study.optimize(max_evaluations=1)

        assert len(result.refinements) == 1
        refinement = result.refinements[0]
        assert refinement is not None
        assert (
            refinement.refined_candidate.stable_id
            == result.observations[0].candidate.stable_id
        )

    def test_optimize_backfills_unrefined_history_when_late_refinement_appears(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[
                (Proposal(candidate=0, proposal_id="p-1"),),
                (Proposal(candidate=3, proposal_id="p-2"),),
            ],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
            kernel=RefinementKernel(),
        )

        result, _ = study.optimize(max_evaluations=2)

        assert tuple(
            observation.proposal.proposal_id for observation in result.observations
        ) == ("p-1", "p-2")
        assert len(result.refinements) == 2
        assert result.refinements[0] is None
        late_refinement = result.refinements[1]
        assert late_refinement is not None
        assert late_refinement.source_candidate == 3
        assert late_refinement.refined_candidate == result.observations[1].candidate

    def test_study_assimilation_uses_outcome_aware_run_method_hook(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = OutcomeAwareBatchQueueOptimizer(
            proposal_batches=[
                (
                    Proposal(candidate=4, proposal_id="p-1"),
                    Proposal(candidate=0, proposal_id="p-2"),
                ),
            ],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
            kernel=RefinementKernel(),
        )

        report, _ = study.run(max_evaluations=2, batch_size=2)

        assert tuple(record.candidate for record in report.records) == (3, 0)
        assert optimizer.seen_changed_leaf_paths == (((),), None)

    def test_study_passes_evaluator_execution_resources_to_kernel(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=4, proposal_id="p-1"),)],
        )
        kernel = RecordingExecutionResourcesKernel()
        evaluator = SequentialEvaluator[int, int]()
        study = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
            kernel=kernel,
        )

        _ = study.step(optimizer.create_initial_state(), batch_size=1)

        assert kernel.last_execution_resources is not None
        assert kernel.last_execution_resources.parallel_owner == "evaluator"
        assert (
            kernel.last_execution_resources.nested_parallelism_policy
            == NestedParallelismPolicy.FORBID
        )
        assert kernel.last_execution_resources.owner_worker_count == 1
        assert kernel.last_execution_resources.owner_backend == "sequential"

    def test_step_rejects_non_positive_batch_size(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=3, proposal_id="p-1"),)],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(problem=problem, run_method=optimizer, evaluator=evaluator)
        state = optimizer.create_initial_state()

        with pytest.raises(ValueError):
            _ = study.step(state, batch_size=0)

    def test_step_rejects_sequential_model_with_batch_size_greater_than_one(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[
                (
                    Proposal(candidate=3, proposal_id="p-1"),
                    Proposal(candidate=1, proposal_id="p-2"),
                ),
            ],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(problem=problem, run_method=optimizer, evaluator=evaluator)
        state = optimizer.create_initial_state()

        with pytest.raises(
            ValueError, match="sequential execution model requires batch_size == 1"
        ):
            _ = study.step(
                state,
                batch_size=2,
                execution_model=SEQUENTIAL_EXECUTION_MODEL,
            )

    def test_step_rejects_unsupported_execution_model(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=3, proposal_id="p-1"),)],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(problem=problem, run_method=optimizer, evaluator=evaluator)
        state = optimizer.create_initial_state()

        with pytest.raises(
            ValueError,
            match="run_method does not support the requested execution model: exact_async",
        ):
            _ = study.step(
                state,
                execution_model=EXACT_ASYNC_EXECUTION_MODEL,
            )

    def test_study_rejects_misaligned_evaluator_outcomes(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[
                (
                    Proposal(candidate=4, proposal_id="p-1"),
                    Proposal(candidate=2, proposal_id="p-2"),
                ),
            ],
        )
        study = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=MisorderedEvaluator(),
        )
        state = optimizer.create_initial_state()

        with pytest.raises(
            ValueError,
            match="attempt batch requests must align with input request order",
        ):
            _ = study.step(state, batch_size=2)

    def test_optimize_allows_zero_evaluations(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(proposal_batches=[])
        evaluator = SequentialEvaluator[int, int]()
        study = Study(problem=problem, run_method=optimizer, evaluator=evaluator)

        result, final_state = study.optimize(max_evaluations=0)

        assert result.observations == ()
        assert result.best_observation is None
        assert result.trace.events == ()
        assert optimizer.is_exhausted(final_state)

    def test_step_rejects_exhausted_optimizer(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(proposal_batches=[])
        evaluator = SequentialEvaluator[int, int]()
        study = Study(problem=problem, run_method=optimizer, evaluator=evaluator)
        state = optimizer.create_initial_state()

        with pytest.raises(RuntimeError, match="exhausted"):
            _ = study.step(state, batch_size=1)

    def test_optimize_stops_when_optimizer_exhausts_before_budget(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[(Proposal(candidate=3, proposal_id="p-1"),)],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(problem=problem, run_method=optimizer, evaluator=evaluator)

        result, _ = study.optimize(max_evaluations=4, batch_size=2)

        assert len(result.observations) == 1
        assert result.evaluation_count == 1
        assert result.observations[0].candidate == 3

    def test_optimize_respects_maximize_direction(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
            direction=OptimizationDirection.MAXIMIZE,
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[
                (
                    Proposal(candidate=1, proposal_id="p-1"),
                    Proposal(candidate=4, proposal_id="p-2"),
                ),
            ],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(problem=problem, run_method=optimizer, evaluator=evaluator)

        result, _ = study.optimize(max_evaluations=2, batch_size=2)

        assert result.best_observation is not None
        assert result.best_observation.candidate == 4
        assert result.best_observation.value == 16.0
        assert result.best_observation.score == -16.0

    def test_optimize_budgets_by_local_optimization_cost_by_default(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[
                (Proposal(candidate=4, proposal_id="p-1"),),
                (Proposal(candidate=2, proposal_id="p-2"),),
            ],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
            kernel=ScoringKernel(),
        )

        result, final_state = study.optimize(
            max_evaluations=7,
        )

        assert len(result.observations) == 1
        assert result.evaluation_count == 7
        assert len(final_state.tell_history) == 1

    def test_optimize_can_ignore_local_optimization_cost_for_budgeting(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = BatchQueueOptimizer(
            proposal_batches=[
                (Proposal(candidate=4, proposal_id="p-1"),),
                (Proposal(candidate=2, proposal_id="p-2"),),
            ],
        )
        evaluator = SequentialEvaluator[int, int]()
        study = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
            kernel=ScoringKernel(),
        )

        result, final_state = study.optimize(
            max_evaluations=2,
            count_evaluation_cost=False,
        )

        assert len(result.observations) == 2
        assert result.evaluation_count == 14
        assert len(final_state.tell_history) == 2
