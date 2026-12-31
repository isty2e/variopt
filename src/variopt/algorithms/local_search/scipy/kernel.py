"""SciPy-backed kernel implementation for continuous local search."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Generic, TypeVar

from typing_extensions import override

from variopt.generic_runtime import FrozenGenericSlotsCompat

from ....artifacts import (
    EvaluationAttemptBatch,
    EvaluationRequest,
    EvaluationSuccess,
    KernelDiagnostics,
    KernelStatus,
    ObservationPayload,
    Proposal,
    ProposalEvaluationSpec,
)
from ....execution import EvaluationBudget, EvaluationBudgetExhausted
from ....kernel import (
    ProposalBatchQuery,
    ProposalKernelHint,
    ProposalLocalSearchContext,
    RequestLocalEpisode,
    RequestLocalEpisodeKernel,
    RequestLocalEvaluationRunner,
)
from ....problem import Problem
from ....spaces import SearchSpace
from ....spaces.projections import ContinuousStructuredSpaceCodec
from ....spaces.types import SpaceCandidateValue
from ..diagnostics import (
    top_level_failure_from_failed_attempts,
)
from ..episode import finish_local_search
from .contracts import ScipyMinimizeMethod
from .results import ScipyMinimizeResult
from .runner import run_scipy_minimize

BoundaryT = TypeVar("BoundaryT")
ContinuousCandidateT = TypeVar("ContinuousCandidateT", bound=SpaceCandidateValue)


def _as_local_search_context(
    hint: ProposalKernelHint | None,
) -> ProposalLocalSearchContext | None:
    """Return one local-search context after validating the kernel hint type."""
    if hint is None:
        return None

    if not isinstance(hint, ProposalLocalSearchContext):
        msg = "SciPy local-search kernel requires ProposalLocalSearchContext hints"
        raise TypeError(msg)

    return hint


@dataclass(slots=True)
class _ContinuousCodecProvider(Generic[BoundaryT, ContinuousCandidateT]):
    space: SearchSpace[BoundaryT, ContinuousCandidateT]
    _codec: ContinuousStructuredSpaceCodec[BoundaryT, ContinuousCandidateT] | None = (
        field(default=None, init=False, repr=False)
    )

    def codec(
        self,
    ) -> ContinuousStructuredSpaceCodec[BoundaryT, ContinuousCandidateT]:
        codec = self._codec
        if codec is None:
            codec = ContinuousStructuredSpaceCodec[
                BoundaryT,
                ContinuousCandidateT,
            ].from_space(self.space)
            self._codec = codec
        return codec


@dataclass(frozen=True, slots=True)
class ScipyMinimizeKernel(
    FrozenGenericSlotsCompat,
    RequestLocalEpisodeKernel[
        BoundaryT,
        ContinuousCandidateT,
        ObservationPayload,
    ],
    Generic[BoundaryT, ContinuousCandidateT],
):
    """SciPy ``minimize`` kernel for continuous structured search spaces.

    Parameters
    ----------
    method : ScipyMinimizeMethod, default="L-BFGS-B"
        SciPy minimization method used for each proposal-local optimization
        episode.
    tolerance : float | None, default=None
        Optional termination tolerance forwarded to SciPy.
    max_iterations : int | None, default=None
        Optional global iteration budget forwarded to SciPy, unless a proposal
        context overrides it.
    max_evaluations : int | None, default=None
        Optional hard objective-call cap for each proposal-local episode.
        Request-local evaluator dispatch requires this explicit cap because
        SciPy iteration counts do not bound objective calls.

    Notes
    -----
    This kernel currently supports only structured spaces whose leaves are all
    ``RealSpace`` instances. It evaluates the objective in the space's
    coordinate system so that log-scaled real variables are optimized in log
    coordinates rather than raw value space.
    """

    method: ScipyMinimizeMethod = "L-BFGS-B"
    tolerance: float | None = None
    max_iterations: int | None = None
    max_evaluations: int | None = None

    def __post_init__(self) -> None:
        """Validate SciPy adapter boundary settings.

        Raises
        ------
        ValueError
            Raised when the configured method, tolerance, or iteration limit is
            invalid.
        """
        if self.method not in {"L-BFGS-B", "Powell"}:
            msg = "method must be 'L-BFGS-B' or 'Powell'"
            raise ValueError(msg)

        if self.tolerance is not None and self.tolerance <= 0.0:
            msg = "tolerance must be positive when provided"
            raise ValueError(msg)

        if self.max_iterations is not None and self.max_iterations <= 0:
            msg = "max_iterations must be positive when provided"
            raise ValueError(msg)
        if self.max_evaluations is not None:
            if type(self.max_evaluations) is not int:
                msg = "max_evaluations must be an exact integer when provided"
                raise TypeError(msg)
            if self.max_evaluations <= 0:
                msg = "max_evaluations must be positive when provided"
                raise ValueError(msg)

    def scipy_options(self) -> dict[str, int]:
        """Return SciPy options derived from kernel settings.

        Returns
        -------
        dict[str, int]
            SciPy options dictionary containing the configured iteration cap
            when one is set.
        """
        if self.max_iterations is None:
            return {}
        return {"maxiter": self.max_iterations}

    def _proposal_context(
        self,
        *,
        query: ProposalBatchQuery[BoundaryT, ContinuousCandidateT, ObservationPayload],
        proposal_index: int,
    ) -> ProposalLocalSearchContext | None:
        """Return the canonical local-search context for one proposal index."""
        if query.proposal_kernel_hints is None:
            return None
        hint = query.proposal_kernel_hints[proposal_index]
        return _as_local_search_context(hint)

    def _evaluate_original_proposal(
        self,
        *,
        query: ProposalBatchQuery[BoundaryT, ContinuousCandidateT, ObservationPayload],
        proposal: Proposal[ContinuousCandidateT],
        proposal_evaluation_spec: ProposalEvaluationSpec | None,
        runner: Callable[
            [ProposalBatchQuery[BoundaryT, ContinuousCandidateT, ObservationPayload]],
            EvaluationAttemptBatch[ContinuousCandidateT, ObservationPayload],
        ],
    ) -> EvaluationAttemptBatch[ContinuousCandidateT, ObservationPayload]:
        """Evaluate one original proposal once without local search."""
        local_attempt = self._evaluate_proposal_attempt(
            query=query,
            proposal=proposal,
            proposal_evaluation_spec=proposal_evaluation_spec,
            runner=runner,
        )
        local_success = local_attempt.single_success_or_none()
        if local_success is None:
            return local_attempt

        return EvaluationAttemptBatch(
            attempts=(
                local_success.with_kernel_diagnostics(
                    KernelDiagnostics(
                        backend="scipy.optimize.minimize",
                        method=self.method,
                        status=KernelStatus.STOPPED,
                        message="local search disabled by run-method context",
                    )
                ),
            )
        )

    def _evaluate_proposal_attempt(
        self,
        *,
        query: ProposalBatchQuery[BoundaryT, ContinuousCandidateT, ObservationPayload],
        proposal: Proposal[ContinuousCandidateT],
        proposal_evaluation_spec: ProposalEvaluationSpec | None,
        runner: Callable[
            [ProposalBatchQuery[BoundaryT, ContinuousCandidateT, ObservationPayload]],
            EvaluationAttemptBatch[ContinuousCandidateT, ObservationPayload],
        ],
    ) -> EvaluationAttemptBatch[ContinuousCandidateT, ObservationPayload]:
        """Evaluate one concrete proposal through the supplied evaluator runner."""
        local_attempts = runner(
            ProposalBatchQuery(
                problem=query.problem,
                proposals=(proposal,),
                execution_resources=query.execution_resources,
                proposal_evaluation_specs=(
                    None
                    if proposal_evaluation_spec is None
                    else (proposal_evaluation_spec,)
                ),
                evaluation_budget=query.evaluation_budget,
            ),
        )
        if local_attempts.attempt_count != 1:
            msg = "kernel runner must return exactly one attempt for one proposal"
            raise ValueError(msg)

        return local_attempts

    def _scipy_options(
        self,
        *,
        context: ProposalLocalSearchContext | None,
    ) -> dict[str, int]:
        """Return SciPy options after one per-proposal budget override."""
        max_iterations = self.max_iterations
        if context is not None and context.local_budget is not None:
            max_iterations = context.local_budget

        if max_iterations is None:
            return {}
        return {"maxiter": max_iterations}

    def _evaluate_candidate_attempt(
        self,
        *,
        query: ProposalBatchQuery[BoundaryT, ContinuousCandidateT, ObservationPayload],
        candidate: ContinuousCandidateT,
        proposal_evaluation_spec: ProposalEvaluationSpec | None,
        runner: Callable[
            [ProposalBatchQuery[BoundaryT, ContinuousCandidateT, ObservationPayload]],
            EvaluationAttemptBatch[ContinuousCandidateT, ObservationPayload],
        ],
    ) -> EvaluationAttemptBatch[ContinuousCandidateT, ObservationPayload]:
        """Evaluate one candidate through the supplied evaluator runner."""
        local_attempts = runner(
            ProposalBatchQuery(
                problem=query.problem,
                proposals=(Proposal(candidate=candidate),),
                execution_resources=query.execution_resources,
                proposal_evaluation_specs=(
                    None
                    if proposal_evaluation_spec is None
                    else (proposal_evaluation_spec,)
                ),
                evaluation_budget=query.evaluation_budget,
            ),
        )
        if local_attempts.attempt_count != 1:
            msg = "kernel runner must return exactly one attempt for one proposal"
            raise ValueError(msg)
        return local_attempts

    def _optimize_proposal(
        self,
        *,
        query: ProposalBatchQuery[BoundaryT, ContinuousCandidateT, ObservationPayload],
        proposal_index: int,
        proposal: Proposal[ContinuousCandidateT],
        codec_provider: Callable[
            [],
            ContinuousStructuredSpaceCodec[BoundaryT, ContinuousCandidateT],
        ],
        runner: Callable[
            [ProposalBatchQuery[BoundaryT, ContinuousCandidateT, ObservationPayload]],
            EvaluationAttemptBatch[ContinuousCandidateT, ObservationPayload],
        ],
        reserved_count: int,
    ) -> EvaluationAttemptBatch[ContinuousCandidateT, ObservationPayload]:
        """Run one local descent episode for one original proposal."""
        context = self._proposal_context(query=query, proposal_index=proposal_index)
        proposal_evaluation_spec = (
            None
            if query.proposal_evaluation_specs is None
            else query.proposal_evaluation_specs[proposal_index]
        )
        if context is not None and not context.enabled:
            return self._evaluate_original_proposal(
                query=query,
                proposal=proposal,
                proposal_evaluation_spec=proposal_evaluation_spec,
                runner=runner,
            )

        failed_attempts: list[
            EvaluationAttemptBatch[ContinuousCandidateT, ObservationPayload]
        ] = []
        codec = codec_provider()
        initial_coordinates = codec.coordinates_from_candidate(proposal.candidate)
        evaluated_attempts_by_coordinates: dict[
            tuple[float, ...],
            EvaluationAttemptBatch[ContinuousCandidateT, ObservationPayload],
        ] = {}
        evaluated_successes_by_coordinates: dict[
            tuple[float, ...],
            EvaluationSuccess[ContinuousCandidateT, ObservationPayload],
        ] = {}

        def record_attempt_success(
            attempt: EvaluationAttemptBatch[ContinuousCandidateT, ObservationPayload],
        ) -> EvaluationSuccess[ContinuousCandidateT, ObservationPayload] | None:
            success = attempt.single_success_or_none()
            if success is None:
                failed_attempts.append(attempt)
            return success

        def successful_evaluation_count() -> int:
            return sum(
                success.evaluation_count
                for success in evaluated_successes_by_coordinates.values()
            )

        def failed_evaluation_count() -> int:
            return sum(attempt.evaluation_count for attempt in failed_attempts)

        def total_evaluation_count() -> int:
            return successful_evaluation_count() + failed_evaluation_count()

        def can_evaluate_local_candidate() -> bool:
            budget = query.evaluation_budget
            within_kernel_limit = (
                self.max_evaluations is None
                or total_evaluation_count() < self.max_evaluations
            )
            return within_kernel_limit and (
                budget is None or budget.can_consume(1 + reserved_count)
            )

        original_request = EvaluationRequest(
            proposal=proposal,
            proposal_evaluation_spec=proposal_evaluation_spec,
        )

        def finish(
            selected: EvaluationSuccess[ContinuousCandidateT, ObservationPayload],
            diagnostics: KernelDiagnostics,
        ) -> EvaluationAttemptBatch[ContinuousCandidateT, ObservationPayload]:
            return finish_local_search(
                request=original_request,
                selected=selected,
                space=codec.space,
                leaf_paths=codec.leaf_paths,
                evaluation_count=total_evaluation_count(),
                diagnostics=diagnostics,
                failed_attempts=failed_attempts,
            )

        def best_available(
            status: KernelStatus,
            message: str,
        ) -> EvaluationAttemptBatch[ContinuousCandidateT, ObservationPayload]:
            if not evaluated_successes_by_coordinates:
                return top_level_failure_from_failed_attempts(
                    failed_attempts, failure_request=original_request
                )
            return finish(
                min(
                    evaluated_successes_by_coordinates.values(),
                    key=lambda success: success.payload.score,
                ),
                KernelDiagnostics(
                    backend="scipy.optimize.minimize",
                    method=self.method,
                    status=status,
                    message=message,
                ),
            )

        def objective_in_coordinate_space(
            coordinates: Sequence[float],
        ) -> float:
            coordinate_key = tuple(float(coordinate) for coordinate in coordinates)
            cached_attempt = evaluated_attempts_by_coordinates.get(coordinate_key)
            if cached_attempt is not None:
                cached_success = cached_attempt.single_success_or_none()
                if cached_success is None:
                    return float("inf")
                return cached_success.payload.score

            if not can_evaluate_local_candidate():
                msg = "evaluation budget exhausted"
                raise EvaluationBudgetExhausted(msg)

            if coordinate_key == initial_coordinates:
                local_attempt = self._evaluate_proposal_attempt(
                    query=query,
                    proposal=proposal,
                    proposal_evaluation_spec=proposal_evaluation_spec,
                    runner=runner,
                )
            else:
                local_candidate = codec.candidate_from_coordinates(
                    proposal.candidate,
                    coordinate_key,
                )
                local_attempt = self._evaluate_candidate_attempt(
                    query=query,
                    candidate=local_candidate,
                    proposal_evaluation_spec=proposal_evaluation_spec,
                    runner=runner,
                )
            evaluated_attempts_by_coordinates[coordinate_key] = local_attempt
            local_success = record_attempt_success(local_attempt)
            if local_success is None:
                return float("inf")

            evaluated_successes_by_coordinates[coordinate_key] = local_success
            return local_success.payload.score

        try:
            scipy_result = ScipyMinimizeResult.from_optimize_result(
                run_scipy_minimize(
                    objective_in_coordinate_space=objective_in_coordinate_space,
                    initial_coordinates=initial_coordinates,
                    method=self.method,
                    coordinate_bounds=codec.coordinate_bounds,
                    tolerance=self.tolerance,
                    options=self._scipy_options(context=context),
                )
            )
        except EvaluationBudgetExhausted:
            if not evaluated_successes_by_coordinates and not failed_attempts:
                raise
            return best_available(
                KernelStatus.STOPPED,
                "evaluation budget exhausted before local convergence",
            )
        if not scipy_result.has_finite_solution:
            original_attempt = evaluated_attempts_by_coordinates.get(
                initial_coordinates,
            )
            original_success = (
                None
                if original_attempt is None
                else original_attempt.single_success_or_none()
            )
            if original_success is None and original_attempt is None:
                if not can_evaluate_local_candidate():
                    if len(evaluated_successes_by_coordinates) == 0:
                        return top_level_failure_from_failed_attempts(
                            failed_attempts, failure_request=original_request
                        )
                    original_success = min(
                        evaluated_successes_by_coordinates.values(),
                        key=lambda success: success.payload.score,
                    )
                else:
                    original_attempt = self._evaluate_proposal_attempt(
                        query=query,
                        proposal=proposal,
                        proposal_evaluation_spec=proposal_evaluation_spec,
                        runner=runner,
                    )
                    evaluated_attempts_by_coordinates[initial_coordinates] = (
                        original_attempt
                    )
                    original_success = record_attempt_success(original_attempt)
                    if original_success is not None:
                        evaluated_successes_by_coordinates[initial_coordinates] = (
                            original_success
                        )

            if original_success is None:
                return top_level_failure_from_failed_attempts(
                    failed_attempts, failure_request=original_request
                )
            return finish(
                original_success, scipy_result.diagnostics(method=self.method)
            )

        optimized_coordinates = scipy_result.coordinates
        cached_optimized_attempt = evaluated_attempts_by_coordinates.get(
            optimized_coordinates,
        )
        cached_optimized_success = (
            None
            if cached_optimized_attempt is None
            else cached_optimized_attempt.single_success_or_none()
        )
        if cached_optimized_success is None:
            if cached_optimized_attempt is not None:
                return best_available(
                    KernelStatus.FAILED, "optimized candidate evaluation failed"
                )

            if not can_evaluate_local_candidate():
                return best_available(
                    KernelStatus.STOPPED,
                    "evaluation budget exhausted before local convergence",
                )

            optimized_candidate = codec.candidate_from_coordinates(
                proposal.candidate,
                optimized_coordinates,
            )
            optimized_attempt = self._evaluate_candidate_attempt(
                query=query,
                candidate=optimized_candidate,
                proposal_evaluation_spec=proposal_evaluation_spec,
                runner=runner,
            )
            evaluated_attempts_by_coordinates[optimized_coordinates] = optimized_attempt
            cached_optimized_success = record_attempt_success(optimized_attempt)
            if cached_optimized_success is None:
                return best_available(
                    KernelStatus.FAILED, "optimized candidate evaluation failed"
                )
            evaluated_successes_by_coordinates[optimized_coordinates] = (
                cached_optimized_success
            )

        return finish(
            cached_optimized_success, scipy_result.diagnostics(method=self.method)
        )

    @override
    def preferred_request_local_evaluation_limit(
        self,
        *,
        problem: Problem[BoundaryT, ContinuousCandidateT, ObservationPayload],
        request: EvaluationRequest[ContinuousCandidateT],
        proposal_kernel_hint: ProposalKernelHint | None,
    ) -> int | None:
        """Return the explicit objective-call cap for one SciPy episode."""
        del problem, request
        context = _as_local_search_context(proposal_kernel_hint)
        if context is not None and not context.enabled:
            return 1
        return self.max_evaluations

    @override
    def run_request_local_episode(
        self,
        *,
        problem: Problem[BoundaryT, ContinuousCandidateT, ObservationPayload],
        episode: RequestLocalEpisode[
            BoundaryT,
            ContinuousCandidateT,
            ObservationPayload,
        ],
        runner: RequestLocalEvaluationRunner[
            ContinuousCandidateT,
            ObservationPayload,
        ],
    ) -> EvaluationAttemptBatch[ContinuousCandidateT, ObservationPayload]:
        """Run one SciPy episode through a bounded worker-local runner."""
        local_budget = EvaluationBudget(episode.evaluation_limit)
        hint = episode.proposal_kernel_hint
        query = ProposalBatchQuery(
            problem=problem,
            proposals=(episode.request.proposal,),
            execution_resources=episode.execution_resources,
            proposal_evaluation_specs=(
                None
                if episode.request.proposal_evaluation_spec is None
                else (episode.request.proposal_evaluation_spec,)
            ),
            proposal_kernel_hints=None if hint is None else (hint,),
            evaluation_budget=local_budget,
        )

        def evaluate_query(
            local_query: ProposalBatchQuery[
                BoundaryT,
                ContinuousCandidateT,
                ObservationPayload,
            ],
        ) -> EvaluationAttemptBatch[ContinuousCandidateT, ObservationPayload]:
            if len(local_query.proposals) != 1:
                msg = "request-local SciPy runners require one proposal"
                raise ValueError(msg)
            proposal_evaluation_spec = (
                None
                if local_query.proposal_evaluation_specs is None
                else local_query.proposal_evaluation_specs[0]
            )
            local_budget.consume(1)
            return runner.evaluate(
                EvaluationRequest(
                    proposal=local_query.proposals[0],
                    proposal_evaluation_spec=proposal_evaluation_spec,
                ),
            )

        codec_provider = _ContinuousCodecProvider[
            BoundaryT,
            ContinuousCandidateT,
        ](space=problem.space)
        return self._optimize_proposal(
            query=query,
            proposal_index=0,
            proposal=episode.request.proposal,
            codec_provider=codec_provider.codec,
            runner=evaluate_query,
            reserved_count=0,
        )

    @override
    def run(
        self,
        query: ProposalBatchQuery[BoundaryT, ContinuousCandidateT, ObservationPayload],
        runner: Callable[
            [ProposalBatchQuery[BoundaryT, ContinuousCandidateT, ObservationPayload]],
            EvaluationAttemptBatch[ContinuousCandidateT, ObservationPayload],
        ],
    ) -> EvaluationAttemptBatch[ContinuousCandidateT, ObservationPayload]:
        """Run proposal-local SciPy minimization for each proposal in a batch.

        Parameters
        ----------
        query : ProposalBatchQuery[BoundaryT, ContinuousCandidateT, ObservationPayload]
            Proposal batch and evaluation context to optimize.
        runner : Callable[[ProposalBatchQuery[BoundaryT, ContinuousCandidateT, ObservationPayload]], EvaluationAttemptBatch[ContinuousCandidateT, ObservationPayload]]
            Evaluator runner used to score proposals during local search.

        Returns
        -------
        EvaluationAttemptBatch[ContinuousCandidateT, ObservationPayload]
            Locally improved top-level attempts with inner failures summarized in diagnostics.
        """
        codec_provider = _ContinuousCodecProvider[
            BoundaryT,
            ContinuousCandidateT,
        ](space=query.problem.space)

        return EvaluationAttemptBatch[
            ContinuousCandidateT,
            ObservationPayload,
        ].concatenate(
            tuple(
                self._optimize_proposal(
                    query=query,
                    proposal_index=proposal_index,
                    proposal=proposal,
                    codec_provider=codec_provider.codec,
                    runner=runner,
                    reserved_count=len(query.proposals) - proposal_index - 1,
                )
                for proposal_index, proposal in enumerate(query.proposals)
            )
        )
