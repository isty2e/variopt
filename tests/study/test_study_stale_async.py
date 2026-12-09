"""Tests for stale-async Study execution."""

from collections.abc import Sequence
from dataclasses import replace
from typing import Protocol, TypeAlias, final, runtime_checkable

import pytest
from typing_extensions import override

import variopt.study.assimilation as study_assimilation
from tests.study_support import (
    AttemptOutOfOrderAsyncEvaluator,
    FailingCandidateObjective,
    FailureRecordingBatchQueueOptimizer,
    FailureRecordingBatchQueueOptimizerState,
    MiscountingAttemptSessionEvaluator,
    OutOfOrderAsyncEvaluator,
    PayloadResumableOutOfOrderAsyncEvaluator,
    RecordingKernel,
    RollingStaleAsyncOptimizer,
    RollingStaleAsyncOptimizerState,
    SessionRecordingAsyncEvaluator,
    ShiftedObservationProtocol,
    SpaceOwnedEqualityAsyncEvaluator,
    SpaceOwnedEqualityCandidate,
    SpaceOwnedEqualityObjective,
    SpaceOwnedEqualityOptimizer,
    SpaceOwnedEqualityOptimizerState,
    SpaceOwnedEqualitySpace,
    SquareObjective,
    make_observation_payload_attempt,
)
from variopt import (
    EvaluationBudgetExhausted,
    EvaluationOutcome,
    EvaluationRequest,
    IntegerSpace,
    Observation,
    Problem,
    Proposal,
    RunExecutionFailed,
    RunMethod,
    RunReport,
    Study,
    UnsupportedEvaluationFailureError,
)
from variopt.artifacts import (
    EvaluationAttemptBatch,
    EvaluationSuccess,
    ObservationPayload,
    Trace,
    TraceEvent,
)
from variopt.evaluators import (
    AsyncEvaluator,
    BatchExecutionFailed,
    CompletionGroup,
    EvaluationBatchHandle,
    EvaluationBatchSession,
)
from variopt.execution import (
    STALE_ASYNC_EXECUTION_MODEL,
    EvaluationBudget,
    ExecutionModel,
    ExecutionResources,
    NestedParallelismPolicy,
)
from variopt.study.stale_async import open_stale_async_batch_session

StaleAsyncOutcome: TypeAlias = EvaluationOutcome[int, Observation[int]]
StaleAsyncCompletionGroup: TypeAlias = CompletionGroup[StaleAsyncOutcome]
StaleAsyncAttemptBatch: TypeAlias = EvaluationAttemptBatch[int, ObservationPayload]
StaleAsyncAttemptCompletionGroup: TypeAlias = CompletionGroup[StaleAsyncAttemptBatch]
StaleAsyncScalarStudy: TypeAlias = Study[
    int,
    int,
    RollingStaleAsyncOptimizerState,
    ObservationPayload,
    Observation[int],
]
StaleAsyncFailureRecordingStudy: TypeAlias = Study[
    int,
    int,
    FailureRecordingBatchQueueOptimizerState,
    ObservationPayload,
    Observation[int],
]
StaleAsyncSpaceOwnedEqualityStudy: TypeAlias = Study[
    int | SpaceOwnedEqualityCandidate,
    SpaceOwnedEqualityCandidate,
    SpaceOwnedEqualityOptimizerState,
    ObservationPayload,
    Observation[SpaceOwnedEqualityCandidate],
]


@runtime_checkable
class StaleAsyncRunFailure(Protocol):
    """Typed shape for hard-failure assertions over stale-async runs."""

    partial_report: RunReport[int, Observation[int]]
    partial_state: RollingStaleAsyncOptimizerState
    cause: Exception


class StaleAsyncTraceFactoryCounter:
    """Trace factory fixture that records stale-async materialization calls."""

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


class FailingSecondBatchAsyncEvaluator(OutOfOrderAsyncEvaluator):
    """Async evaluator that fails a later active batch after a refill opens."""

    cancelled_batch_ids: tuple[str, ...]

    def __init__(self) -> None:
        super().__init__()
        self.cancelled_batch_ids = ()

    @override
    def poll(
        self,
        handle: EvaluationBatchHandle,
    ) -> Sequence[StaleAsyncCompletionGroup]:
        if handle.batch_id == "batch-1":
            raise BatchExecutionFailed(
                handle=handle,
                kind="infrastructure",
                cause=RuntimeError("forced mid-sweep failure"),
            )

        return super().poll(handle)

    @override
    def cancel(self, handle: EvaluationBatchHandle) -> None:
        self.cancelled_batch_ids += (handle.batch_id,)
        super().cancel(handle)

    @override
    def poll_attempts(
        self,
        handle: EvaluationBatchHandle,
    ) -> Sequence[StaleAsyncAttemptCompletionGroup]:
        if handle.batch_id == "attempt-batch-1":
            raise BatchExecutionFailed(
                handle=handle,
                kind="infrastructure",
                cause=RuntimeError("forced mid-sweep failure"),
            )

        return super().poll_attempts(handle)

    @override
    def cancel_attempts(self, handle: EvaluationBatchHandle) -> None:
        self.cancelled_batch_ids += (handle.batch_id,)
        super().cancel_attempts(handle)


@final
class CancelFailingSecondBatchAsyncEvaluator(FailingSecondBatchAsyncEvaluator):
    """Async evaluator whose first cancellation fails during cleanup."""

    @override
    def cancel(self, handle: EvaluationBatchHandle) -> None:
        self.cancelled_batch_ids += (handle.batch_id,)
        if handle.batch_id == "batch-0":
            raise RuntimeError("forced cancellation failure")

        OutOfOrderAsyncEvaluator.cancel(self, handle)

    @override
    def cancel_attempts(self, handle: EvaluationBatchHandle) -> None:
        self.cancelled_batch_ids += (handle.batch_id,)
        if handle.batch_id == "attempt-batch-0":
            raise RuntimeError("forced cancellation failure")

        OutOfOrderAsyncEvaluator.cancel_attempts(self, handle)


@final
class CancellationRecordingSessionAsyncEvaluator(SessionRecordingAsyncEvaluator):
    """Session-recording evaluator that also records attempt cancellations."""

    cancelled_batch_ids: tuple[str, ...]

    def __init__(self) -> None:
        super().__init__()
        self.cancelled_batch_ids = ()

    @override
    def cancel_attempts(self, handle: EvaluationBatchHandle) -> None:
        self.cancelled_batch_ids += (handle.batch_id,)
        super().cancel_attempts(handle)


@final
class AskRecordingStaleAsyncOptimizer(
    RunMethod[RollingStaleAsyncOptimizerState, Proposal[int], Observation[int]],
):
    """Stale-async optimizer that records whether ask was called."""

    _initial_proposals: tuple[Proposal[int], ...]
    ask_count: int

    def __init__(self, proposals: Sequence[Proposal[int]]) -> None:
        self._initial_proposals = tuple(proposals)
        self.ask_count = 0

    @override
    def create_initial_state(self) -> RollingStaleAsyncOptimizerState:
        return RollingStaleAsyncOptimizerState(
            queued_proposals=self._initial_proposals,
        )

    @override
    def is_exhausted(self, state: RollingStaleAsyncOptimizerState) -> bool:
        return len(state.queued_proposals) == 0

    @override
    def ask(
        self,
        state: RollingStaleAsyncOptimizerState,
        batch_size: int = 1,
    ) -> tuple[tuple[Proposal[int], ...], RollingStaleAsyncOptimizerState]:
        self.ask_count += 1
        proposal_batch = state.queued_proposals[:batch_size]
        return (
            proposal_batch,
            RollingStaleAsyncOptimizerState(
                queued_proposals=state.queued_proposals[len(proposal_batch) :],
                ask_history=state.ask_history + (batch_size,),
                tell_history=state.tell_history,
            ),
        )

    @override
    def tell(
        self,
        state: RollingStaleAsyncOptimizerState,
        observations: Sequence[Observation[int]],
    ) -> RollingStaleAsyncOptimizerState:
        return RollingStaleAsyncOptimizerState(
            queued_proposals=state.queued_proposals,
            ask_history=state.ask_history,
            tell_history=state.tell_history + (tuple(observations),),
        )

    @override
    def supported_execution_models(self) -> frozenset[ExecutionModel]:
        return frozenset({STALE_ASYNC_EXECUTION_MODEL})


@final
class AttemptOnlyEvaluator:
    """Evaluator that can evaluate attempts but cannot open async sessions."""

    evaluate_attempt_count: int

    def __init__(self) -> None:
        self.evaluate_attempt_count = 0

    def execution_resources(self) -> ExecutionResources:
        return ExecutionResources(
            parallel_owner="evaluator",
            nested_parallelism_policy=NestedParallelismPolicy.FORBID,
        )

    def evaluate_attempts(
        self,
        problem: Problem[int, int],
        requests: Sequence[EvaluationRequest[int]],
    ) -> EvaluationAttemptBatch[int, ObservationPayload]:
        _ = problem, requests
        self.evaluate_attempt_count += 1
        return EvaluationAttemptBatch(attempts=())


@final
class PendingAskUnsafeRollingStaleAsyncOptimizer(
    RunMethod[RollingStaleAsyncOptimizerState, Proposal[int], Observation[int]],
):
    """Rolling optimizer whose post-ask state is not checkpoint-safe."""

    _initial_proposals: tuple[Proposal[int], ...]

    def __init__(self, proposals: Sequence[Proposal[int]]) -> None:
        self._initial_proposals = tuple(proposals)

    @override
    def create_initial_state(self) -> RollingStaleAsyncOptimizerState:
        return RollingStaleAsyncOptimizerState(
            queued_proposals=self._initial_proposals,
        )

    @override
    def is_exhausted(self, state: RollingStaleAsyncOptimizerState) -> bool:
        return len(state.queued_proposals) == 0

    @override
    def ask(
        self,
        state: RollingStaleAsyncOptimizerState,
        batch_size: int = 1,
    ) -> tuple[tuple[Proposal[int], ...], RollingStaleAsyncOptimizerState]:
        proposal_batch = state.queued_proposals[:batch_size]
        return (
            proposal_batch,
            RollingStaleAsyncOptimizerState(
                queued_proposals=state.queued_proposals[len(proposal_batch) :],
                ask_history=state.ask_history + (batch_size,),
                tell_history=state.tell_history,
            ),
        )

    @override
    def tell(
        self,
        state: RollingStaleAsyncOptimizerState,
        observations: Sequence[Observation[int]],
    ) -> RollingStaleAsyncOptimizerState:
        spawned_proposals = tuple(
            Proposal(
                candidate=observation.candidate + 10,
                proposal_id=f"spawn-{observation.proposal.proposal_id}",
            )
            for observation in observations
            if observation.candidate < 10
        )
        return RollingStaleAsyncOptimizerState(
            queued_proposals=state.queued_proposals + spawned_proposals,
            ask_history=state.ask_history,
            tell_history=state.tell_history + (tuple(observations),),
        )

    @override
    def is_checkpoint_safe_state(
        self,
        state: RollingStaleAsyncOptimizerState,
    ) -> bool:
        return len(state.ask_history) == len(state.tell_history)

    @override
    def supported_execution_models(self) -> frozenset[ExecutionModel]:
        return frozenset({STALE_ASYNC_EXECUTION_MODEL})


@final
class CheckpointingBatchQueueOptimizer(FailureRecordingBatchQueueOptimizer):
    """Serve a bounded batch queue and checkpoint after complete issued blocks."""

    def __init__(
        self,
        proposal_batches: list[tuple[Proposal[int], ...]],
        *,
        checkpoint_interval: int,
    ) -> None:
        super().__init__(proposal_batches=proposal_batches)
        self._proposal_count = sum(len(batch) for batch in proposal_batches)
        self._checkpoint_interval = checkpoint_interval

    @override
    def ask(
        self,
        state: FailureRecordingBatchQueueOptimizerState,
        batch_size: int = 1,
    ) -> tuple[tuple[Proposal[int], ...], FailureRecordingBatchQueueOptimizerState]:
        proposals, next_state = super().ask(state, batch_size=batch_size)
        if len(proposals) <= batch_size:
            return proposals, next_state

        return proposals[:batch_size], replace(
            next_state,
            remaining_batches=(proposals[batch_size:],) + next_state.remaining_batches,
        )

    @override
    def is_checkpoint_safe_state(
        self,
        state: FailureRecordingBatchQueueOptimizerState,
    ) -> bool:
        issued = self._proposal_count - sum(
            len(batch) for batch in state.remaining_batches
        )
        completed = sum(len(batch) for batch in state.tell_history) + sum(
            len(batch) for batch in state.failure_history
        )
        return issued == completed and completed % self._checkpoint_interval == 0


@final
class TellFailingStaleAsyncOptimizer(
    RunMethod[RollingStaleAsyncOptimizerState, Proposal[int], Observation[int]],
):
    """Stale-async optimizer that fails when assimilating completed records."""

    _initial_proposals: tuple[Proposal[int], ...]

    def __init__(self, proposals: Sequence[Proposal[int]]) -> None:
        self._initial_proposals = tuple(proposals)

    @override
    def create_initial_state(self) -> RollingStaleAsyncOptimizerState:
        return RollingStaleAsyncOptimizerState(
            queued_proposals=self._initial_proposals,
        )

    @override
    def is_exhausted(self, state: RollingStaleAsyncOptimizerState) -> bool:
        return len(state.queued_proposals) == 0

    @override
    def ask(
        self,
        state: RollingStaleAsyncOptimizerState,
        batch_size: int = 1,
    ) -> tuple[tuple[Proposal[int], ...], RollingStaleAsyncOptimizerState]:
        proposal_batch = state.queued_proposals[:batch_size]
        return (
            proposal_batch,
            RollingStaleAsyncOptimizerState(
                queued_proposals=state.queued_proposals[len(proposal_batch) :],
                ask_history=state.ask_history + (batch_size,),
                tell_history=state.tell_history,
            ),
        )

    @override
    def tell(
        self,
        state: RollingStaleAsyncOptimizerState,
        observations: Sequence[Observation[int]],
    ) -> RollingStaleAsyncOptimizerState:
        _ = state, observations
        msg = "forced stale tell failure"
        raise RuntimeError(msg)

    @override
    def supported_execution_models(self) -> frozenset[ExecutionModel]:
        return frozenset({STALE_ASYNC_EXECUTION_MODEL})


@final
class ScriptedNonBlockingAttemptBatchSession(
    EvaluationBatchSession[StaleAsyncAttemptBatch],
):
    """Batch session whose poll results follow a deterministic script."""

    _handle: EvaluationBatchHandle
    _poll_results: list[tuple[StaleAsyncAttemptCompletionGroup, ...]]
    _cancelled_handles: list[EvaluationBatchHandle] | None

    def __init__(
        self,
        *,
        handle: EvaluationBatchHandle,
        poll_results: Sequence[tuple[StaleAsyncAttemptCompletionGroup, ...]],
        cancelled_handles: list[EvaluationBatchHandle] | None = None,
    ) -> None:
        self._handle = handle
        self._poll_results = list(poll_results)
        self._cancelled_handles = cancelled_handles

    @property
    @override
    def handle(self) -> EvaluationBatchHandle:
        return self._handle

    @override
    def poll(
        self,
    ) -> tuple[StaleAsyncAttemptCompletionGroup, ...]:
        if len(self._poll_results) == 0:
            return ()
        return self._poll_results.pop(0)

    @override
    def cancel(self) -> None:
        if self._cancelled_handles is not None:
            self._cancelled_handles.append(self.handle)
        self._poll_results.clear()


@final
class GroupedSessionAsyncEvaluator(SessionRecordingAsyncEvaluator):
    """Record submissions and return a deterministic partition of completions."""

    def __init__(
        self,
        *,
        completion_group_size: int,
        groups_per_poll: int,
        reverse_groups: bool = False,
        evaluation_counts: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__()
        self._completion_group_size = completion_group_size
        self._groups_per_poll = groups_per_poll
        self._reverse_groups = reverse_groups
        self._evaluation_counts = evaluation_counts
        self.submitted_candidates: list[int] = []

    def _attempt_for_request(
        self,
        problem: Problem[int, int],
        request: EvaluationRequest[int],
    ) -> StaleAsyncAttemptBatch:
        attempt = make_observation_payload_attempt(problem=problem, request=request)
        if self._evaluation_counts is None:
            return attempt

        evaluation_count = self._evaluation_counts[request.candidate]
        return EvaluationAttemptBatch(
            attempts=tuple(
                replace(slot, evaluation_count=evaluation_count)
                for slot in attempt.attempts
            ),
        )

    @override
    def open_attempt_session(
        self,
        problem: Problem[int, int],
        requests: Sequence[EvaluationRequest[int]],
    ) -> EvaluationBatchSession[StaleAsyncAttemptBatch]:
        self.opened_batch_sizes += (len(requests),)
        self.submitted_candidates.extend(request.candidate for request in requests)
        handle = EvaluationBatchHandle(
            batch_id=f"grouped-batch-{len(self.opened_batch_sizes)}",
            request_count=len(requests),
        )
        attempts = tuple(
            self._attempt_for_request(problem, request) for request in requests
        )
        groups = tuple(
            CompletionGroup(
                start_index=start,
                outcomes=attempts[start : start + self._completion_group_size],
            )
            for start in range(0, len(attempts), self._completion_group_size)
        )
        if self._reverse_groups:
            groups = groups[::-1]

        return ScriptedNonBlockingAttemptBatchSession(
            handle=handle,
            poll_results=tuple(
                groups[start : start + self._groups_per_poll]
                for start in range(0, len(groups), self._groups_per_poll)
            ),
        )


@final
class BudgetExhaustingAttemptAsyncEvaluator(
    AsyncEvaluator[
        Problem[int, int],
        EvaluationRequest[int],
        StaleAsyncOutcome,
    ],
):
    """Attempt-session evaluator whose completions overrun logical budget."""

    _next_batch_id: int
    _evaluation_count: int
    _cancelled_handles: list[EvaluationBatchHandle]

    def __init__(self, *, evaluation_count: int) -> None:
        self._next_batch_id = 0
        self._evaluation_count = evaluation_count
        self._cancelled_handles = []

    @property
    def cancelled_batch_ids(self) -> tuple[str, ...]:
        """Return batch ids cancelled through active-session cleanup."""
        return tuple(handle.batch_id for handle in self._cancelled_handles)

    @override
    def open_session(
        self,
        problem: Problem[int, int],
        requests: Sequence[EvaluationRequest[int]],
    ) -> EvaluationBatchSession[StaleAsyncOutcome]:
        _ = problem, requests
        msg = "budget-exhaustion test double only supports attempt sessions"
        raise NotImplementedError(msg)

    def open_attempt_session(
        self,
        problem: Problem[int, int],
        requests: Sequence[EvaluationRequest[int]],
    ) -> EvaluationBatchSession[StaleAsyncAttemptBatch]:
        handle = EvaluationBatchHandle(
            batch_id=f"budget-attempt-batch-{self._next_batch_id}",
            request_count=len(requests),
        )
        self._next_batch_id += 1
        completion_groups = tuple(
            CompletionGroup(
                start_index=index,
                outcomes=(
                    self._with_reported_evaluation_count(
                        make_observation_payload_attempt(
                            problem=problem,
                            request=request,
                        ),
                    ),
                ),
            )
            for index, request in reversed(tuple(enumerate(requests)))
        )
        return ScriptedNonBlockingAttemptBatchSession(
            handle=handle,
            poll_results=tuple((group,) for group in completion_groups),
            cancelled_handles=self._cancelled_handles,
        )

    def _with_reported_evaluation_count(
        self,
        attempt: StaleAsyncAttemptBatch,
    ) -> StaleAsyncAttemptBatch:
        success = attempt.single_success_or_none()
        if success is None:
            return attempt

        return EvaluationAttemptBatch(
            attempts=(
                EvaluationSuccess(
                    request=success.request,
                    payload=success.payload,
                    evaluation_count=self._evaluation_count,
                    refinement=success.refinement,
                    kernel_diagnostics=success.kernel_diagnostics,
                ),
            ),
        )

    @override
    def submit_batch(
        self,
        problem: Problem[int, int],
        requests: Sequence[EvaluationRequest[int]],
    ) -> EvaluationBatchHandle:
        _ = problem, requests
        msg = "budget-exhaustion test double only supports attempt sessions"
        raise NotImplementedError(msg)

    @override
    def poll(
        self,
        handle: EvaluationBatchHandle,
    ) -> Sequence[StaleAsyncCompletionGroup]:
        _ = handle
        msg = "budget-exhaustion test double only supports attempt polling"
        raise NotImplementedError(msg)

    @override
    def cancel(self, handle: EvaluationBatchHandle) -> None:
        _ = handle
        msg = "budget-exhaustion test double only supports attempt cancellation"
        raise NotImplementedError(msg)


@final
class HolAvoidanceAsyncEvaluator(
    AsyncEvaluator[
        Problem[int, int],
        EvaluationRequest[int],
        StaleAsyncOutcome,
    ],
):
    """Async evaluator with one empty earlier poll before a ready later batch."""

    _next_batch_id: int
    _sessions: dict[str, ScriptedNonBlockingAttemptBatchSession]

    def __init__(self) -> None:
        self._next_batch_id = 0
        self._sessions = {}

    @override
    def open_session(
        self,
        problem: Problem[int, int],
        requests: Sequence[EvaluationRequest[int]],
    ) -> EvaluationBatchSession[StaleAsyncOutcome]:
        _ = problem, requests
        msg = "HOL avoidance test double only supports attempt-batch sessions"
        raise NotImplementedError(msg)

    def open_attempt_session(
        self,
        problem: Problem[int, int],
        requests: Sequence[EvaluationRequest[int]],
    ) -> EvaluationBatchSession[StaleAsyncAttemptBatch]:
        handle = EvaluationBatchHandle(
            batch_id=f"attempt-batch-{self._next_batch_id}",
            request_count=len(requests),
        )
        self._next_batch_id += 1
        attempts: tuple[StaleAsyncAttemptBatch, ...] = tuple(
            make_observation_payload_attempt(problem=problem, request=request)
            for request in requests
        )
        poll_results: tuple[tuple[StaleAsyncAttemptCompletionGroup, ...], ...]
        if handle.batch_id == "attempt-batch-0":
            poll_results = (
                (CompletionGroup(start_index=1, outcomes=(attempts[1],)),),
                (),
                (CompletionGroup(start_index=0, outcomes=(attempts[0],)),),
            )
        else:
            poll_results = ((CompletionGroup(start_index=0, outcomes=(attempts[0],)),),)
        session = ScriptedNonBlockingAttemptBatchSession(
            handle=handle,
            poll_results=poll_results,
        )
        self._sessions[handle.batch_id] = session
        return session

    @override
    def submit_batch(
        self,
        problem: Problem[int, int],
        requests: Sequence[EvaluationRequest[int]],
    ) -> EvaluationBatchHandle:
        return self.open_attempt_session(problem, requests).handle

    @override
    def poll(
        self,
        handle: EvaluationBatchHandle,
    ) -> Sequence[StaleAsyncCompletionGroup]:
        _ = handle
        msg = "HOL avoidance test double only supports attempt-batch polling"
        raise NotImplementedError(msg)

    @override
    def cancel(self, handle: EvaluationBatchHandle) -> None:
        _ = handle
        msg = "HOL avoidance test double only supports attempt-batch cancellation"
        raise NotImplementedError(msg)

    def poll_attempts(
        self,
        handle: EvaluationBatchHandle,
    ) -> Sequence[StaleAsyncAttemptCompletionGroup]:
        return self._sessions[handle.batch_id].poll()

    def cancel_attempts(self, handle: EvaluationBatchHandle) -> None:
        self._sessions[handle.batch_id].cancel()


def check_stale_async_slot_budget(
    *,
    max_evaluations: int,
    batch_size: int,
    ask_width: int,
    completion_layout: tuple[int, int, bool],
    evaluation_counts: tuple[int, ...],
    failed_candidates: tuple[int, ...],
    checkpoint_interval: int | None,
) -> None:
    """Check submission and report invariants for a finite, ordered proposal queue."""
    proposal_count = len(evaluation_counts)
    proposals = tuple(
        Proposal(candidate=index, proposal_id=f"candidate-{index}")
        for index in range(proposal_count)
    )
    optimizer = CheckpointingBatchQueueOptimizer(
        proposal_batches=[
            proposals[start : start + ask_width]
            for start in range(0, proposal_count, ask_width)
        ],
        checkpoint_interval=checkpoint_interval or 1,
    )
    completion_group_size, groups_per_poll, reverse_groups = completion_layout
    evaluator = GroupedSessionAsyncEvaluator(
        completion_group_size=completion_group_size,
        groups_per_poll=groups_per_poll,
        reverse_groups=reverse_groups,
        evaluation_counts=evaluation_counts,
    )
    problem = Problem(
        space=IntegerSpace(low=0, high=max(1, proposal_count)),
        objective=FailingCandidateObjective(failed_candidates),
    )
    study: StaleAsyncFailureRecordingStudy = Study(
        problem=problem,
        run_method=optimizer,
        evaluator=evaluator,
    )

    report, state = study.run(
        max_evaluations=max_evaluations,
        batch_size=batch_size,
        execution_model=STALE_ASYNC_EXECUTION_MODEL,
        count_evaluation_cost=False,
        stop_at_checkpoint_boundary=checkpoint_interval is not None,
    )

    slot_limit = min(max_evaluations, proposal_count)
    submitted_count = len(evaluator.submitted_candidates)
    retained_count = len(report.records) + len(report.failures)
    assert retained_count <= submitted_count <= slot_limit
    assert evaluator.submitted_candidates == list(range(submitted_count))

    if checkpoint_interval is None:
        assert retained_count == submitted_count == slot_limit
    else:
        assert retained_count % checkpoint_interval == 0
        if slot_limit <= checkpoint_interval:
            assert submitted_count == slot_limit
            assert retained_count == (
                slot_limit if slot_limit == checkpoint_interval else 0
            )

    # Any retained cut is a prefix: the queue is ordered and checkpointable
    # only when all its issued requests have finished.
    failed = frozenset(failed_candidates)
    assert sorted(record.candidate for record in report.records) == [
        index for index in range(retained_count) if index not in failed
    ]
    assert sorted(failure.candidate for failure in report.failures) == [
        index for index in range(retained_count) if index in failed
    ]
    assert report.evaluation_count == sum(evaluation_counts[:retained_count])
    assert (
        tuple(proposal for batch in state.remaining_batches for proposal in batch)
        == (proposals[retained_count:])
    )


class StudyStaleAsyncTests:
    """Coverage for stale-async Study execution behavior."""

    def test_step_rejects_stale_async_model_outside_run_or_optimize(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = RollingStaleAsyncOptimizer(
            proposals=(Proposal(candidate=3, proposal_id="p-1"),),
        )
        evaluator = OutOfOrderAsyncEvaluator()
        study: StaleAsyncScalarStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )
        state = optimizer.create_initial_state()

        with pytest.raises(
            NotImplementedError,
            match="stale_async execution model is only supported by Study.run and Study.optimize",
        ):
            _ = study.step(
                state,
                execution_model=STALE_ASYNC_EXECUTION_MODEL,
            )

    def test_run_preflights_attempt_session_capability_before_ask_or_budget(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = AskRecordingStaleAsyncOptimizer(
            proposals=(Proposal(candidate=3, proposal_id="p-1"),),
        )
        evaluator = AttemptOnlyEvaluator()
        state = optimizer.create_initial_state()
        budget = EvaluationBudget(1)

        with pytest.raises(
            TypeError,
            match="stale_async evaluator must expose attempt-batch sessions",
        ):
            _ = open_stale_async_batch_session(
                async_evaluator=evaluator,
                problem=problem,
                run_method_ask=optimizer.ask,
                proposal_evaluation_specs_for=optimizer.proposal_evaluation_specs,
                state=state,
                batch_size=1,
                evaluation_budget=budget,
            )

        assert optimizer.ask_count == 0
        assert evaluator.evaluate_attempt_count == 0
        assert budget.remaining == 1

    def test_run_stale_async_assimilates_incrementally_and_refills_frontier(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=20),
            objective=SquareObjective(),
        )
        optimizer = RollingStaleAsyncOptimizer(
            proposals=(
                Proposal(candidate=4, proposal_id="p-1"),
                Proposal(candidate=2, proposal_id="p-2"),
            ),
        )
        evaluator = OutOfOrderAsyncEvaluator()
        study: StaleAsyncScalarStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        report, final_state = study.run(
            max_evaluations=4,
            batch_size=2,
            execution_model=STALE_ASYNC_EXECUTION_MODEL,
        )

        assert final_state.ask_history == (2, 1, 1)
        assert tuple(
            observation.proposal.proposal_id
            for observation_batch in final_state.tell_history
            for observation in observation_batch
        ) == ("p-2", "p-1", "spawn-p-2", "spawn-p-1")
        assert tuple(
            observation.proposal.proposal_id for observation in report.records
        ) == ("p-2", "p-1", "spawn-p-2", "spawn-p-1")
        assert report.refinements == ()

    @pytest.mark.parametrize(
        "count_evaluation_cost", [False, True], ids=["attempt-slots", "evaluation-cost"]
    )
    @pytest.mark.parametrize(
        ("max_evaluations", "expected_batch_sizes", "expected_ids"),
        [
            (0, (), ()),
            (1, (1,), ("p-1",)),
            (2, (2,), ("p-2", "p-1")),
            (3, (2, 1), ("p-2", "p-1", "spawn-p-2")),
        ],
    )
    def test_run_stale_async_keeps_submissions_within_budget(
        self,
        count_evaluation_cost: bool,
        max_evaluations: int,
        expected_batch_sizes: tuple[int, ...],
        expected_ids: tuple[str, ...],
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=20),
            objective=SquareObjective(),
        )
        optimizer = RollingStaleAsyncOptimizer(
            proposals=(
                Proposal(candidate=4, proposal_id="p-1"),
                Proposal(candidate=2, proposal_id="p-2"),
            ),
        )
        evaluator = SessionRecordingAsyncEvaluator()
        study: StaleAsyncScalarStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        report, final_state = study.run(
            max_evaluations=max_evaluations,
            batch_size=2,
            execution_model=STALE_ASYNC_EXECUTION_MODEL,
            count_evaluation_cost=count_evaluation_cost,
        )

        assert evaluator.opened_batch_sizes == expected_batch_sizes
        assert final_state.ask_history == expected_batch_sizes
        assert report.evaluation_count == max_evaluations
        assert (
            tuple(record.proposal.proposal_id for record in report.records)
            == expected_ids
        )

    @pytest.mark.parametrize(
        ("completion_group_size", "expected_tell_sizes"),
        [(1, (1, 1, 1)), (2, (2, 1))],
    )
    def test_run_stale_async_caps_refills_after_a_poll(
        self,
        completion_group_size: int,
        expected_tell_sizes: tuple[int, ...],
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=20),
            objective=SquareObjective(),
        )
        optimizer = RollingStaleAsyncOptimizer(
            proposals=(
                Proposal(candidate=4, proposal_id="p-1"),
                Proposal(candidate=2, proposal_id="p-2"),
            ),
        )
        evaluator = GroupedSessionAsyncEvaluator(
            completion_group_size=completion_group_size,
            groups_per_poll=2,
        )
        study: StaleAsyncScalarStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        report, final_state = study.run(
            max_evaluations=3,
            batch_size=2,
            execution_model=STALE_ASYNC_EXECUTION_MODEL,
            count_evaluation_cost=False,
        )

        assert evaluator.opened_batch_sizes == (2, 1)
        assert final_state.ask_history == (2, 1)
        assert (
            tuple(len(batch) for batch in final_state.tell_history)
            == expected_tell_sizes
        )
        assert tuple(record.proposal.proposal_id for record in report.records) == (
            "p-1",
            "p-2",
            "spawn-p-1",
        )
        assert report.evaluation_count == 3

    @pytest.mark.parametrize("max_evaluations", [2, 5, 11])
    @pytest.mark.parametrize("checkpoint_interval", [None, 2, 4])
    @pytest.mark.parametrize(
        ("batch_size", "ask_width", "completion_layout"),
        [
            pytest.param(4, 6, (1, 1, True), id="out-of-order"),
            pytest.param(6, 3, (1, 2, False), id="short-ask-multi-group"),
            pytest.param(5, 5, (2, 1, True), id="coalesced-out-of-order"),
        ],
    )
    def test_run_stale_async_preserves_slot_budget_properties(
        self,
        max_evaluations: int,
        checkpoint_interval: int | None,
        batch_size: int,
        ask_width: int,
        completion_layout: tuple[int, int, bool],
    ) -> None:
        check_stale_async_slot_budget(
            max_evaluations=max_evaluations,
            batch_size=batch_size,
            ask_width=ask_width,
            completion_layout=completion_layout,
            evaluation_counts=(0, 2, 9, 1, 0, 3, 1, 8),
            failed_candidates=(0, 2, 5),
            checkpoint_interval=checkpoint_interval,
        )

    def test_run_stale_async_charges_actual_submissions_including_failed_attempts(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=FailingCandidateObjective(failed_candidates=(2,)),
        )
        first, second, third, fourth, surplus = (
            Proposal(candidate=index, proposal_id=f"p-{index}") for index in range(1, 6)
        )
        optimizer = FailureRecordingBatchQueueOptimizer(
            proposal_batches=[(first, second), (third,), (fourth,), (surplus,)],
        )
        evaluator = SessionRecordingAsyncEvaluator()
        study: StaleAsyncFailureRecordingStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        report, final_state = study.run(
            max_evaluations=4,
            batch_size=4,
            execution_model=STALE_ASYNC_EXECUTION_MODEL,
            count_evaluation_cost=False,
        )

        assert evaluator.opened_batch_sizes == (2, 1, 1)
        assert final_state.ask_history == (4, 1, 1)
        assert final_state.remaining_batches == ((surplus,),)
        assert tuple(failure.proposal_id for failure in report.failures) == ("p-2",)
        assert tuple(record.proposal.proposal_id for record in report.records) == (
            "p-1",
            "p-3",
            "p-4",
        )
        assert report.evaluation_count == 4

    @pytest.mark.parametrize("count_evaluation_cost", [True, False])
    def test_run_stale_async_rejects_negative_budget_before_opening_session(
        self,
        *,
        count_evaluation_cost: bool,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=20),
            objective=SquareObjective(),
        )
        optimizer = RollingStaleAsyncOptimizer(
            proposals=(Proposal(candidate=4, proposal_id="p-1"),),
        )
        evaluator = SessionRecordingAsyncEvaluator()
        study: StaleAsyncScalarStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        with pytest.raises(ValueError, match="max_evaluations must be non-negative"):
            _ = study.run(
                max_evaluations=-1,
                batch_size=1,
                execution_model=STALE_ASYNC_EXECUTION_MODEL,
                count_evaluation_cost=count_evaluation_cost,
            )

        assert evaluator.opened_batch_sizes == ()

    def test_optimize_stale_async_rejects_negative_budget_before_opening_session(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=20),
            objective=SquareObjective(),
        )
        optimizer = RollingStaleAsyncOptimizer(
            proposals=(Proposal(candidate=4, proposal_id="p-1"),),
        )
        evaluator = SessionRecordingAsyncEvaluator()
        study: StaleAsyncScalarStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        with pytest.raises(ValueError, match="max_evaluations must be non-negative"):
            _ = study.optimize(
                max_evaluations=-1,
                batch_size=1,
                execution_model=STALE_ASYNC_EXECUTION_MODEL,
            )

        assert evaluator.opened_batch_sizes == ()

    @pytest.mark.parametrize(
        "count_evaluation_cost", [False, True], ids=["attempt-slots", "evaluation-cost"]
    )
    def test_run_stale_async_stops_refill_after_checkpoint_safe_boundary(
        self,
        count_evaluation_cost: bool,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=20),
            objective=SquareObjective(),
        )
        optimizer = PendingAskUnsafeRollingStaleAsyncOptimizer(
            proposals=(
                Proposal(candidate=4, proposal_id="p-1"),
                Proposal(candidate=2, proposal_id="p-2"),
            ),
        )
        evaluator = CancellationRecordingSessionAsyncEvaluator()
        study: StaleAsyncScalarStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        report, final_state = study.run(
            max_evaluations=4,
            batch_size=2,
            execution_model=STALE_ASYNC_EXECUTION_MODEL,
            count_evaluation_cost=count_evaluation_cost,
            stop_at_checkpoint_boundary=True,
        )

        assert evaluator.opened_batch_sizes == (2,)
        assert evaluator.cancelled_batch_ids == ("attempt-batch-0",)
        assert tuple(record.proposal.proposal_id for record in report.records) == (
            "p-2",
        )
        assert final_state.tell_history == ((report.records[0],),)

    @pytest.mark.parametrize(
        ("checkpoint_interval", "expected_ids"),
        [(1, ("p-2", "p-1", "p-3")), (4, ())],
        ids=["reaches-checkpoint", "drains-and-rolls-back"],
    )
    def test_run_stale_async_checkpoint_respects_slot_budget(
        self,
        checkpoint_interval: int,
        expected_ids: tuple[str, ...],
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        first, second, third, surplus = (
            Proposal(candidate=index, proposal_id=f"p-{index}") for index in range(1, 5)
        )
        optimizer = CheckpointingBatchQueueOptimizer(
            proposal_batches=[(first, second), (third,), (surplus,)],
            checkpoint_interval=checkpoint_interval,
        )
        evaluator = CancellationRecordingSessionAsyncEvaluator()
        study: StaleAsyncFailureRecordingStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        report, final_state = study.run(
            max_evaluations=3,
            batch_size=2,
            execution_model=STALE_ASYNC_EXECUTION_MODEL,
            count_evaluation_cost=False,
            stop_at_checkpoint_boundary=True,
        )

        assert evaluator.opened_batch_sizes == (2, 1)
        assert evaluator.pending_attempt_batch_ids == ()
        assert optimizer.is_checkpoint_safe_state(final_state)
        assert (
            tuple(record.proposal.proposal_id for record in report.records)
            == expected_ids
        )
        assert report.evaluation_count == len(expected_ids)
        if expected_ids:
            assert final_state.remaining_batches == ((surplus,),)
        else:
            assert final_state == optimizer.create_initial_state()
            assert evaluator.cancelled_batch_ids == ()

    def test_run_stale_async_keeps_refilling_without_unsafe_checkpoint_segment(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=20),
            objective=SquareObjective(),
        )
        optimizer = RollingStaleAsyncOptimizer(
            proposals=(
                Proposal(candidate=4, proposal_id="p-1"),
                Proposal(candidate=2, proposal_id="p-2"),
            ),
        )
        evaluator = SessionRecordingAsyncEvaluator()
        study: StaleAsyncScalarStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        report, final_state = study.run(
            max_evaluations=3,
            batch_size=2,
            execution_model=STALE_ASYNC_EXECUTION_MODEL,
            stop_at_checkpoint_boundary=True,
        )

        assert evaluator.opened_batch_sizes == (2, 1)
        assert final_state.ask_history == (2, 1)
        assert tuple(record.proposal.proposal_id for record in report.records) == (
            "p-2",
            "p-1",
            "spawn-p-2",
        )

    def test_run_stale_async_checkpoint_snapshots_do_not_materialize_trace_each_step(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=20),
            objective=SquareObjective(),
        )
        optimizer = RollingStaleAsyncOptimizer(
            proposals=(
                Proposal(candidate=4, proposal_id="p-1"),
                Proposal(candidate=2, proposal_id="p-2"),
            ),
        )
        evaluator = SessionRecordingAsyncEvaluator()
        study: StaleAsyncScalarStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )
        trace_counter = StaleAsyncTraceFactoryCounter()
        monkeypatch.setattr(study_assimilation, "Trace", trace_counter)

        report, final_state = study.run(
            max_evaluations=3,
            batch_size=2,
            execution_model=STALE_ASYNC_EXECUTION_MODEL,
            stop_at_checkpoint_boundary=True,
        )

        assert tuple(record.proposal.proposal_id for record in report.records) == (
            "p-2",
            "p-1",
            "spawn-p-2",
        )
        assert final_state.ask_history == (2, 1)
        assert len(trace_counter.calls) == 1
        assert len(trace_counter.calls[0]) == 3

    def test_run_stale_async_safe_boundary_return_survives_cancel_failure(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=20),
            objective=SquareObjective(),
        )
        optimizer = PendingAskUnsafeRollingStaleAsyncOptimizer(
            proposals=(
                Proposal(candidate=4, proposal_id="p-1"),
                Proposal(candidate=2, proposal_id="p-2"),
            ),
        )
        evaluator = CancelFailingSecondBatchAsyncEvaluator()
        study: StaleAsyncScalarStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        report, final_state = study.run(
            max_evaluations=4,
            batch_size=2,
            execution_model=STALE_ASYNC_EXECUTION_MODEL,
            stop_at_checkpoint_boundary=True,
        )

        assert evaluator.cancelled_batch_ids == ("attempt-batch-0",)
        assert tuple(record.proposal.proposal_id for record in report.records) == (
            "p-2",
        )
        assert final_state.tell_history == ((report.records[0],),)

    def test_run_stale_async_returns_checkpoint_snapshot_after_budget_exhaustion(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=20),
            objective=SquareObjective(),
        )
        optimizer = PendingAskUnsafeRollingStaleAsyncOptimizer(
            proposals=(
                Proposal(candidate=4, proposal_id="p-1"),
                Proposal(candidate=2, proposal_id="p-2"),
            ),
        )
        evaluator = BudgetExhaustingAttemptAsyncEvaluator(evaluation_count=7)
        study: StaleAsyncScalarStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        report, final_state = study.run(
            max_evaluations=2,
            batch_size=2,
            execution_model=STALE_ASYNC_EXECUTION_MODEL,
            stop_at_checkpoint_boundary=True,
        )

        assert report.records == ()
        assert report.failures == ()
        assert report.evaluation_count == 0
        assert final_state == optimizer.create_initial_state()
        assert evaluator.cancelled_batch_ids == ("budget-attempt-batch-0",)

    def test_run_stale_async_keeps_budget_exhaustion_without_checkpoint_boundary(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=20),
            objective=SquareObjective(),
        )
        optimizer = PendingAskUnsafeRollingStaleAsyncOptimizer(
            proposals=(
                Proposal(candidate=4, proposal_id="p-1"),
                Proposal(candidate=2, proposal_id="p-2"),
            ),
        )
        evaluator = BudgetExhaustingAttemptAsyncEvaluator(evaluation_count=7)
        study: StaleAsyncScalarStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        with pytest.raises(EvaluationBudgetExhausted):
            _ = study.run(
                max_evaluations=2,
                batch_size=2,
                execution_model=STALE_ASYNC_EXECUTION_MODEL,
            )

        assert evaluator.cancelled_batch_ids == ("budget-attempt-batch-0",)

    def test_run_stale_async_refills_by_slots_and_reports_logical_cost(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=20),
            objective=SquareObjective(),
        )
        optimizer = RollingStaleAsyncOptimizer(
            proposals=(
                Proposal(candidate=4, proposal_id="p-1"),
                Proposal(candidate=2, proposal_id="p-2"),
            ),
        )
        evaluator = BudgetExhaustingAttemptAsyncEvaluator(evaluation_count=7)
        study: StaleAsyncScalarStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        report, final_state = study.run(
            max_evaluations=2,
            batch_size=1,
            execution_model=STALE_ASYNC_EXECUTION_MODEL,
            count_evaluation_cost=False,
        )

        assert final_state.ask_history == (1, 1)
        assert tuple(
            proposal.proposal_id for proposal in final_state.queued_proposals
        ) == (
            "spawn-p-1",
            "spawn-p-2",
        )
        assert tuple(record.proposal.proposal_id for record in report.records) == (
            "p-1",
            "p-2",
        )
        assert report.evaluation_count == 14

    @pytest.mark.parametrize("evaluation_count", [1, 7])
    def test_run_stale_async_attempt_slot_budget_failure_reports_evaluation_cost(
        self,
        evaluation_count: int,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = TellFailingStaleAsyncOptimizer(
            proposals=(
                Proposal(candidate=2, proposal_id="p-1"),
                Proposal(candidate=3, proposal_id="p-2"),
            ),
        )
        evaluator = BudgetExhaustingAttemptAsyncEvaluator(
            evaluation_count=evaluation_count,
        )
        study: StaleAsyncScalarStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        try:
            _ = study.run(
                max_evaluations=2,
                batch_size=2,
                execution_model=STALE_ASYNC_EXECUTION_MODEL,
                count_evaluation_cost=False,
            )
        except RuntimeError as raw_exception:
            assert isinstance(raw_exception, StaleAsyncRunFailure)
            exception: StaleAsyncRunFailure = raw_exception
            assert type(raw_exception) is RunExecutionFailed
        else:
            pytest.fail("expected stale-async tell failure")

        assert tuple(
            record.proposal.proposal_id for record in exception.partial_report.records
        ) == ("p-2",)
        assert exception.partial_report.evaluation_count == evaluation_count
        assert evaluator.cancelled_batch_ids == ("budget-attempt-batch-0",)

    @pytest.mark.parametrize("reject_refill", [False, True], ids=["initial", "refill"])
    @pytest.mark.parametrize("cancel_raises", [False, True])
    @pytest.mark.parametrize(
        "count_evaluation_cost", [False, True], ids=["attempt-slots", "evaluation-cost"]
    )
    def test_run_stale_async_cancels_rejected_attempt_session(
        self,
        reject_refill: bool,
        cancel_raises: bool,
        count_evaluation_cost: bool,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        first, second, third = (
            Proposal(candidate=index, proposal_id=f"p-{index}") for index in range(1, 4)
        )
        optimizer = FailureRecordingBatchQueueOptimizer(
            proposal_batches=[(first, second), (third,)],
        )
        rejected_index = int(reject_refill)
        evaluator = MiscountingAttemptSessionEvaluator(
            miscount_open_index=rejected_index,
            cancel_raises=cancel_raises,
        )
        study: StaleAsyncFailureRecordingStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        with pytest.raises(
            RunExecutionFailed,
            match="requests must align with batch_session.handle.request_count",
        ) as error:
            _ = study.run(
                max_evaluations=3,
                batch_size=2,
                execution_model=STALE_ASYNC_EXECUTION_MODEL,
                count_evaluation_cost=count_evaluation_cost,
            )

        rejected_id = f"payload-attempt-batch-{rejected_index}"
        expected_cancelled = (rejected_id,)
        if reject_refill:
            expected_cancelled += ("payload-attempt-batch-0",)
        assert isinstance(error.value.cause, ValueError)
        assert evaluator.opened_batch_sizes == ((2, 1) if reject_refill else (2,))
        assert evaluator.cancelled_batch_ids == expected_cancelled
        assert evaluator.pending_attempt_batch_ids == (
            (rejected_id,) if cancel_raises else ()
        )
        assert tuple(
            record.proposal.proposal_id for record in error.value.partial_report.records
        ) == (("p-2",) if reject_refill else ())
        assert error.value.partial_report.evaluation_count == (
            (2 if count_evaluation_cost else 0) + rejected_index
        )

    def test_run_stale_async_cancels_pending_session_after_empty_refill(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = FailureRecordingBatchQueueOptimizer(
            proposal_batches=[
                (
                    Proposal(candidate=2, proposal_id="p-1"),
                    Proposal(candidate=3, proposal_id="p-2"),
                ),
                (),
            ],
        )
        evaluator = CancellationRecordingSessionAsyncEvaluator()
        study: StaleAsyncFailureRecordingStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        with pytest.raises(
            RunExecutionFailed, match="run_method returned no proposals"
        ) as error:
            _ = study.run(
                max_evaluations=3,
                batch_size=2,
                execution_model=STALE_ASYNC_EXECUTION_MODEL,
                count_evaluation_cost=False,
            )

        assert evaluator.opened_batch_sizes == (2,)
        assert evaluator.cancelled_batch_ids == ("attempt-batch-0",)
        assert error.value.partial_report.evaluation_count == 1

    def test_run_stale_async_materializes_payload_groups_before_feedback(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=20),
            objective=SquareObjective(),
        )
        optimizer = RollingStaleAsyncOptimizer(
            proposals=(
                Proposal(candidate=4, proposal_id="p-1"),
                Proposal(candidate=2, proposal_id="p-2"),
            ),
        )
        evaluator = PayloadResumableOutOfOrderAsyncEvaluator()
        study: Study[
            int,
            int,
            RollingStaleAsyncOptimizerState,
            ObservationPayload,
            Observation[int],
        ] = Study(problem=problem, run_method=optimizer, evaluator=evaluator)

        report, final_state = study.run(
            max_evaluations=3,
            batch_size=2,
            execution_model=STALE_ASYNC_EXECUTION_MODEL,
        )

        assert final_state.ask_history == (2, 1)
        assert all(isinstance(record, Observation) for record in report.records)
        assert tuple(record.proposal.proposal_id for record in report.records) == (
            "p-2",
            "p-1",
            "spawn-p-2",
        )
        assert tuple(
            record.proposal.proposal_id
            for record_batch in final_state.tell_history
            for record in record_batch
        ) == ("p-2", "p-1", "spawn-p-2")

    def test_run_stale_async_polls_ready_later_session_after_empty_earlier_session(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=20),
            objective=SquareObjective(),
        )
        optimizer = RollingStaleAsyncOptimizer(
            proposals=(
                Proposal(candidate=4, proposal_id="p-1"),
                Proposal(candidate=2, proposal_id="p-2"),
            ),
        )
        evaluator = HolAvoidanceAsyncEvaluator()
        study: StaleAsyncScalarStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        report, final_state = study.run(
            max_evaluations=3,
            batch_size=2,
            execution_model=STALE_ASYNC_EXECUTION_MODEL,
        )

        assert tuple(record.proposal.proposal_id for record in report.records) == (
            "p-2",
            "spawn-p-2",
            "p-1",
        )
        assert tuple(
            observation.proposal.proposal_id
            for observation_batch in final_state.tell_history
            for observation in observation_batch
        ) == ("p-2", "spawn-p-2", "p-1")

    def test_run_stale_async_records_out_of_order_attempt_failures(self) -> None:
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
        evaluator = AttemptOutOfOrderAsyncEvaluator()
        study: StaleAsyncFailureRecordingStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        report, final_state = study.run(
            max_evaluations=3,
            batch_size=3,
            execution_model=STALE_ASYNC_EXECUTION_MODEL,
        )

        assert tuple(record.proposal.proposal_id for record in report.records) == (
            "p-3",
            "p-1",
        )
        assert all(type(success.payload) is Observation for success in report.successes)
        assert tuple(failure.proposal_id for failure in report.failures) == ("p-2",)
        assert report.evaluation_count == 3
        assert tuple(
            failure_proposal_id
            for failure_batch in final_state.failure_history
            for failure_proposal_id in failure_batch
        ) == ("p-2",)
        assert tuple(
            record.proposal.proposal_id
            for record_batch in final_state.tell_history
            for record in record_batch
        ) == ("p-3", "p-1")

    def test_run_stale_async_tell_failure_preserves_completed_attempts(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=FailingCandidateObjective(failed_candidates=(5,)),
        )
        optimizer = RollingStaleAsyncOptimizer(
            proposals=(
                Proposal(candidate=2, proposal_id="p-1"),
                Proposal(candidate=5, proposal_id="p-2"),
            ),
        )
        evaluator = AttemptOutOfOrderAsyncEvaluator()
        study: StaleAsyncScalarStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        try:
            _ = study.run(
                max_evaluations=2,
                batch_size=2,
                execution_model=STALE_ASYNC_EXECUTION_MODEL,
            )
        except RuntimeError as raw_exception:
            assert isinstance(raw_exception, StaleAsyncRunFailure)
            exception: StaleAsyncRunFailure = raw_exception
            assert type(raw_exception) is RunExecutionFailed
        else:
            pytest.fail("expected stale-async tell failure")

        assert isinstance(exception.cause, UnsupportedEvaluationFailureError)
        assert exception.partial_report.records == ()
        assert tuple(
            failure.proposal_id for failure in exception.partial_report.failures
        ) == ("p-2",)
        assert exception.partial_report.evaluation_count == 2
        assert exception.partial_state.tell_history == ()

    def test_run_stale_async_tell_failure_preserves_successful_completed_group(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=10),
            objective=SquareObjective(),
        )
        optimizer = TellFailingStaleAsyncOptimizer(
            proposals=(Proposal(candidate=2, proposal_id="p-1"),),
        )
        evaluator = OutOfOrderAsyncEvaluator()
        study: StaleAsyncScalarStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        try:
            _ = study.run(
                max_evaluations=1,
                batch_size=1,
                execution_model=STALE_ASYNC_EXECUTION_MODEL,
            )
        except RuntimeError as raw_exception:
            assert isinstance(raw_exception, StaleAsyncRunFailure)
            exception: StaleAsyncRunFailure = raw_exception
            assert type(raw_exception) is RunExecutionFailed
        else:
            pytest.fail("expected stale-async tell failure")

        assert isinstance(exception.cause, RuntimeError)
        assert tuple(
            record.proposal.proposal_id for record in exception.partial_report.records
        ) == ("p-1",)
        assert exception.partial_report.failures == ()
        assert exception.partial_report.evaluation_count == 1
        assert exception.partial_state.tell_history == ()

    def test_run_stale_async_cancels_refill_opened_before_mid_sweep_failure(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=20),
            objective=SquareObjective(),
        )
        optimizer = RollingStaleAsyncOptimizer(
            proposals=(
                Proposal(candidate=4, proposal_id="p-1"),
                Proposal(candidate=2, proposal_id="p-2"),
            ),
        )
        evaluator = FailingSecondBatchAsyncEvaluator()
        study: StaleAsyncScalarStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        try:
            _ = study.run(
                max_evaluations=4,
                batch_size=2,
                execution_model=STALE_ASYNC_EXECUTION_MODEL,
            )
        except RuntimeError as exception:
            exception_message = str(exception)
            assert type(exception) is RunExecutionFailed
            assert "attempt-batch-1" in exception_message
            assert isinstance(exception.__cause__, BatchExecutionFailed)
        else:
            pytest.fail("expected stale-async run failure")

        assert "attempt-batch-2" in evaluator.cancelled_batch_ids

    def test_run_stale_async_cancels_remaining_sessions_after_cancel_failure(
        self,
    ) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=20),
            objective=SquareObjective(),
        )
        optimizer = RollingStaleAsyncOptimizer(
            proposals=(
                Proposal(candidate=4, proposal_id="p-1"),
                Proposal(candidate=2, proposal_id="p-2"),
            ),
        )
        evaluator = CancelFailingSecondBatchAsyncEvaluator()
        study: StaleAsyncScalarStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        try:
            _ = study.run(
                max_evaluations=4,
                batch_size=2,
                execution_model=STALE_ASYNC_EXECUTION_MODEL,
            )
        except RuntimeError as exception:
            exception_message = str(exception)
            assert type(exception) is RunExecutionFailed
            assert "attempt-batch-1" in exception_message
            assert isinstance(exception.__cause__, BatchExecutionFailed)
        else:
            pytest.fail("expected stale-async run failure")

        assert evaluator.cancelled_batch_ids == (
            "attempt-batch-0",
            "attempt-batch-1",
            "attempt-batch-2",
        )

    def test_run_stale_async_buffers_trace_events_without_trace_append(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def reject_trace_append(_trace: Trace, _event: TraceEvent) -> Trace:
            raise AssertionError(
                "stale-async run should buffer trace events before materialization",
            )

        monkeypatch.setattr(Trace, "append", reject_trace_append)
        problem = Problem(
            space=IntegerSpace(low=0, high=20),
            objective=SquareObjective(),
        )
        optimizer = RollingStaleAsyncOptimizer(
            proposals=(
                Proposal(candidate=4, proposal_id="p-1"),
                Proposal(candidate=2, proposal_id="p-2"),
            ),
        )
        evaluator = OutOfOrderAsyncEvaluator()
        study: StaleAsyncScalarStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        report, _ = study.run(
            max_evaluations=2,
            batch_size=2,
            execution_model=STALE_ASYNC_EXECUTION_MODEL,
        )

        assert tuple(record.proposal.proposal_id for record in report.records) == (
            "p-2",
            "p-1",
        )
        assert len(report.trace.events) == 2

    def test_run_stale_async_preserves_refinement_completion_order(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=20),
            evaluation_protocol=ShiftedObservationProtocol(),
        )
        optimizer = RollingStaleAsyncOptimizer(
            proposals=(
                Proposal(candidate=14, proposal_id="p-1"),
                Proposal(candidate=12, proposal_id="p-2"),
            ),
        )
        evaluator = OutOfOrderAsyncEvaluator(attach_refinement=True)
        study: StaleAsyncScalarStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        report, final_state = study.run(
            max_evaluations=2,
            batch_size=2,
            execution_model=STALE_ASYNC_EXECUTION_MODEL,
        )

        assert tuple(record.proposal.proposal_id for record in report.records) == (
            "p-2",
            "p-1",
        )
        assert tuple(record.candidate for record in report.records) == (12, 14)
        assert len(report.refinements) == 2
        first_refinement = report.refinements[0]
        second_refinement = report.refinements[1]
        assert first_refinement is not None
        assert second_refinement is not None
        assert first_refinement.source_candidate == 12
        assert first_refinement.refined_candidate == 12
        assert second_refinement.source_candidate == 14
        assert second_refinement.refined_candidate == 14
        assert tuple(
            observation.proposal.proposal_id
            for observation_batch in final_state.tell_history
            for observation in observation_batch
        ) == ("p-2", "p-1")

    def test_run_stale_async_uses_space_candidate_equality_for_refinement(
        self,
    ) -> None:
        problem = Problem(
            space=SpaceOwnedEqualitySpace(),
            objective=SpaceOwnedEqualityObjective(),
        )
        optimizer = SpaceOwnedEqualityOptimizer()
        evaluator = SpaceOwnedEqualityAsyncEvaluator()
        study: StaleAsyncSpaceOwnedEqualityStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        report, _ = study.run(
            max_evaluations=1,
            execution_model=STALE_ASYNC_EXECUTION_MODEL,
        )

        assert len(report.refinements) == 1
        refinement = report.refinements[0]
        assert refinement is not None
        assert (
            refinement.refined_candidate.stable_id
            == report.records[0].candidate.stable_id
        )

    def test_optimize_stale_async_uses_space_candidate_equality_for_refinement(
        self,
    ) -> None:
        problem = Problem(
            space=SpaceOwnedEqualitySpace(),
            objective=SpaceOwnedEqualityObjective(),
        )
        optimizer = SpaceOwnedEqualityOptimizer()
        evaluator = SpaceOwnedEqualityAsyncEvaluator()
        study: StaleAsyncSpaceOwnedEqualityStudy = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
        )

        result, _ = study.optimize(
            max_evaluations=1,
            execution_model=STALE_ASYNC_EXECUTION_MODEL,
        )

        assert len(result.refinements) == 1
        refinement = result.refinements[0]
        assert refinement is not None
        assert (
            refinement.refined_candidate.stable_id
            == result.observations[0].candidate.stable_id
        )

    def test_optimize_stale_async_projects_completion_order_refinements(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=20),
            evaluation_protocol=ShiftedObservationProtocol(),
        )
        optimizer = RollingStaleAsyncOptimizer(
            proposals=(
                Proposal(candidate=14, proposal_id="p-1"),
                Proposal(candidate=12, proposal_id="p-2"),
            ),
        )
        evaluator = OutOfOrderAsyncEvaluator(attach_refinement=True)
        study = Study(problem=problem, run_method=optimizer, evaluator=evaluator)

        result, final_state = study.optimize(
            max_evaluations=2,
            batch_size=2,
            execution_model=STALE_ASYNC_EXECUTION_MODEL,
        )

        assert tuple(
            observation.proposal.proposal_id for observation in result.observations
        ) == ("p-2", "p-1")
        assert tuple(observation.candidate for observation in result.observations) == (
            12,
            14,
        )
        assert len(result.refinements) == 2
        first_refinement = result.refinements[0]
        second_refinement = result.refinements[1]
        assert first_refinement is not None
        assert second_refinement is not None
        assert first_refinement.source_candidate == 12
        assert first_refinement.refined_candidate == 12
        assert second_refinement.source_candidate == 14
        assert second_refinement.refined_candidate == 14
        assert tuple(
            observation.proposal.proposal_id
            for observation_batch in final_state.tell_history
            for observation in observation_batch
        ) == ("p-2", "p-1")

    def test_run_stale_async_rejects_non_direct_kernel(self) -> None:
        problem = Problem(
            space=IntegerSpace(low=0, high=20),
            objective=SquareObjective(),
        )
        optimizer = RollingStaleAsyncOptimizer(
            proposals=(Proposal(candidate=4, proposal_id="p-1"),),
        )
        evaluator = OutOfOrderAsyncEvaluator()
        study = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=evaluator,
            kernel=RecordingKernel(),
        )

        with pytest.raises(
            TypeError,
            match="stale_async execution model currently requires DirectKernel",
        ):
            _ = study.run(
                max_evaluations=1,
                execution_model=STALE_ASYNC_EXECUTION_MODEL,
            )
