"""Sampled-neighborhood kernel for structured discrete local search."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Generic

import numpy as np
from typing_extensions import override

from variopt.generic_runtime import FrozenGenericSlotsCompat

from ....artifacts import (
    EvaluationAttemptBatch,
    EvaluationRequest,
    KernelDiagnostics,
    KernelStatus,
    ObservationPayload,
    Proposal,
    ProposalEvaluationSpec,
)
from ....kernel import (
    ProposalBatchQuery,
    ProposalKernelHint,
    ProposalLocalSearchContext,
    RequestLocalEpisode,
    RequestLocalEpisodeKernel,
    RequestLocalEvaluationRunner,
)
from ....problem import Problem
from ....randomness import RandomSeed, RandomStateSnapshot
from ....spaces import LeafPath
from .neighborhood import (
    BoundaryT,
    DiscreteLeafSpace,
    StructuredCandidateT,
    require_independent_local_search_leaves,
)
from .runtime.episodes import (
    prepare_structured_request_local_runtime,
    structured_episode_has_random_state,
    structured_episode_is_disabled,
    structured_episode_max_steps,
    structured_local_search_context,
)
from .runtime.prepared import (
    PreparedStructuredLocalSearchRuntime,
    prepare_structured_local_search_runtime,
    structured_episode_attempt_batch,
)
from .runtime.search import sample_structured_discrete_neighborhood


@dataclass(frozen=True, slots=True)
class StructuredStochasticNeighborhoodKernel(
    FrozenGenericSlotsCompat,
    RequestLocalEpisodeKernel[
        BoundaryT,
        StructuredCandidateT,
        ObservationPayload,
    ],
    Generic[BoundaryT, StructuredCandidateT],
):
    """Bounded stochastic single-leaf local-search kernel for discrete spaces.

    Parameters
    ----------
    max_steps : int, default=8
        Maximum number of improving steps accepted for each proposal.
    max_neighbors_per_step : int, default=8
        Number of sampled moves considered at each local-search step.
    max_categorical_neighbors_per_leaf : int | None, default=None
        Optional cap on categorical alternatives sampled per leaf.
    random_state : RandomSeed, optional
        Seed used to initialize the fallback neighborhood-sampling stream when
        a proposal does not provide an episode-local random-state snapshot.
    """

    max_steps: int = 8
    max_neighbors_per_step: int = 8
    max_categorical_neighbors_per_leaf: int | None = None
    random_state: RandomSeed = 0
    _random_state_snapshot: RandomStateSnapshot = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        """Validate stochastic local-search budgets.

        Raises
        ------
        ValueError
            Raised when any configured budget or categorical cap is invalid.
        """
        if self.max_steps <= 0:
            msg = "max_steps must be positive"
            raise ValueError(msg)

        if self.max_neighbors_per_step <= 0:
            msg = "max_neighbors_per_step must be positive"
            raise ValueError(msg)

        if (
            self.max_categorical_neighbors_per_leaf is not None
            and self.max_categorical_neighbors_per_leaf <= 0
        ):
            msg = "max_categorical_neighbors_per_leaf must be positive when provided"
            raise ValueError(msg)

        object.__setattr__(
            self,
            "_random_state_snapshot",
            RandomStateSnapshot.from_seed(self.random_state),
        )

    def _evaluate_candidate_attempt(
        self,
        *,
        runtime: PreparedStructuredLocalSearchRuntime[BoundaryT, StructuredCandidateT],
        candidate: StructuredCandidateT,
        proposal: Proposal[StructuredCandidateT] | None = None,
        proposal_evaluation_spec: ProposalEvaluationSpec | None,
    ) -> EvaluationAttemptBatch[StructuredCandidateT, ObservationPayload]:
        """Evaluate one candidate through the supplied evaluator runner."""
        return runtime.evaluate_candidate_attempt(
            candidate=candidate,
            proposal=proposal,
            proposal_evaluation_spec=proposal_evaluation_spec,
        )

    def _evaluate_original_proposal(
        self,
        *,
        runtime: PreparedStructuredLocalSearchRuntime[BoundaryT, StructuredCandidateT],
        proposal: Proposal[StructuredCandidateT],
        proposal_evaluation_spec: ProposalEvaluationSpec | None,
    ) -> EvaluationAttemptBatch[StructuredCandidateT, ObservationPayload]:
        """Evaluate one original proposal once without local search."""
        return runtime.evaluate_original_proposal(
            proposal=proposal,
            proposal_evaluation_spec=proposal_evaluation_spec,
            method="sampled_leafwise_first_improvement",
        )

    def _proposal_context(
        self,
        *,
        runtime: PreparedStructuredLocalSearchRuntime[BoundaryT, StructuredCandidateT],
        proposal_index: int,
    ) -> ProposalLocalSearchContext | None:
        """Return the canonical local-search context for one proposal index."""
        return runtime.proposal_context(proposal_index=proposal_index)

    def _episode_max_steps(
        self,
        *,
        runtime: PreparedStructuredLocalSearchRuntime[BoundaryT, StructuredCandidateT],
        context: ProposalLocalSearchContext | None,
    ) -> int:
        """Return the per-episode step budget after context overrides."""
        return runtime.episode_max_steps(
            default_max_steps=self.max_steps,
            context=context,
        )

    def _ordered_leaf_schedule(
        self,
        *,
        runtime: PreparedStructuredLocalSearchRuntime[BoundaryT, StructuredCandidateT],
        context: ProposalLocalSearchContext | None,
    ) -> tuple[tuple[LeafPath, DiscreteLeafSpace], ...]:
        """Return the leaf traversal order after one proposal-specific reordering."""
        return runtime.ordered_leaf_schedule(context=context)

    def _optimize_proposal(
        self,
        *,
        runtime: PreparedStructuredLocalSearchRuntime[BoundaryT, StructuredCandidateT],
        proposal_index: int,
        proposal: Proposal[StructuredCandidateT],
        random_state: np.random.RandomState,
        reserved_count: int,
    ) -> EvaluationAttemptBatch[StructuredCandidateT, ObservationPayload]:
        """Run one bounded stochastic local-search episode for one proposal."""
        space = runtime.neighborhood.space
        space.validate(proposal.candidate)
        failed_attempts: list[
            EvaluationAttemptBatch[StructuredCandidateT, ObservationPayload]
        ] = []
        context = self._proposal_context(runtime=runtime, proposal_index=proposal_index)
        proposal_evaluation_spec = runtime.proposal_evaluation_spec(
            proposal_index=proposal_index,
        )
        if context is not None and not context.enabled:
            return self._evaluate_original_proposal(
                runtime=runtime,
                proposal=proposal,
                proposal_evaluation_spec=proposal_evaluation_spec,
            )
        episode_random_state = random_state
        if context is not None and context.random_state_snapshot is not None:
            episode_random_state = context.random_state_snapshot.materialize()

        current_attempt = self._evaluate_candidate_attempt(
            runtime=runtime,
            candidate=proposal.candidate,
            proposal=proposal,
            proposal_evaluation_spec=proposal_evaluation_spec,
        )
        current_success = current_attempt.single_success_or_none()
        if current_success is None:
            failed_attempts.append(current_attempt)
            return structured_episode_attempt_batch(
                success=None,
                failed_attempts=failed_attempts,
            )

        current_candidate = current_success.candidate
        current_value = current_success.payload.value
        current_score = current_success.payload.score
        evaluation_count = current_success.evaluation_count
        completed_steps = 0
        episode_max_steps = self._episode_max_steps(runtime=runtime, context=context)
        leaf_schedule = self._ordered_leaf_schedule(
            runtime=runtime,
            context=context,
        )
        found_full_neighborhood_stop = False
        budget_exhausted = False

        while completed_steps < episode_max_steps:
            sampled_neighborhood = sample_structured_discrete_neighborhood(
                runtime=runtime,
                current_candidate=current_candidate,
                leaf_schedule=leaf_schedule,
                random_state=episode_random_state,
                max_neighbors_per_step=self.max_neighbors_per_step,
                max_categorical_neighbors_per_leaf=(
                    self.max_categorical_neighbors_per_leaf
                ),
            )
            found_full_neighborhood_stop = sampled_neighborhood.covers_full_neighborhood

            improved = False
            for move in sampled_neighborhood.moves:
                if not runtime.can_evaluate(reserved_count=reserved_count):
                    budget_exhausted = True
                    break
                proposed_candidate = space.replace_leaf_values_in_validated_candidate(
                    current_candidate,
                    {move.path: move.replacement},
                )
                proposed_attempt = self._evaluate_candidate_attempt(
                    runtime=runtime,
                    candidate=proposed_candidate,
                    proposal_evaluation_spec=proposal_evaluation_spec,
                )
                evaluation_count += proposed_attempt.evaluation_count
                proposed_success = proposed_attempt.single_success_or_none()
                if proposed_success is None:
                    failed_attempts.append(proposed_attempt)
                    continue
                proposed_score = proposed_success.payload.score
                if proposed_score < current_score:
                    current_candidate = proposed_success.candidate
                    current_value = proposed_success.payload.value
                    current_score = proposed_score
                    completed_steps += 1
                    improved = True
                    break

            if budget_exhausted:
                break
            if not improved:
                break

        status = KernelStatus.STOPPED
        message = "max_steps reached before stochastic local-search termination"
        if budget_exhausted:
            message = "evaluation budget exhausted before local convergence"
        elif completed_steps < episode_max_steps:
            if found_full_neighborhood_stop:
                status = KernelStatus.CONVERGED
                message = "no improving move found in the full discrete neighborhood"
            else:
                message = "no improving move found in the sampled discrete neighborhood"

        refinement = None
        if completed_steps > 0:
            refinement = runtime.candidate_refinement(
                source_candidate=proposal.candidate,
                refined_candidate=current_candidate,
            )

        success = runtime.scalar_success(
            proposal=proposal,
            proposal_evaluation_spec=proposal_evaluation_spec,
            candidate=current_candidate,
            value=current_value,
            evaluation_count=evaluation_count,
            kernel_diagnostics=KernelDiagnostics(
                backend="structured.local_search",
                method="sampled_leafwise_first_improvement",
                status=status,
                message=message,
            ),
            refinement=refinement,
        )
        return structured_episode_attempt_batch(
            success=success,
            failed_attempts=failed_attempts,
        )

    @override
    def preferred_request_local_evaluation_limit(
        self,
        *,
        problem: Problem[BoundaryT, StructuredCandidateT, ObservationPayload],
        request: EvaluationRequest[StructuredCandidateT],
        proposal_kernel_hint: ProposalKernelHint | None,
    ) -> int | None:
        """Return a finite cap when the proposal owns an RNG snapshot."""
        del request
        context = structured_local_search_context(proposal_kernel_hint)
        if structured_episode_is_disabled(context):
            return 1
        if not structured_episode_has_random_state(context):
            return None

        require_independent_local_search_leaves(problem.space)
        max_steps = structured_episode_max_steps(
            default_max_steps=self.max_steps,
            context=context,
        )
        return 1 + max_steps * self.max_neighbors_per_step

    @override
    def run_request_local_episode(
        self,
        *,
        problem: Problem[BoundaryT, StructuredCandidateT, ObservationPayload],
        episode: RequestLocalEpisode[
            BoundaryT,
            StructuredCandidateT,
            ObservationPayload,
        ],
        runner: RequestLocalEvaluationRunner[
            StructuredCandidateT,
            ObservationPayload,
        ],
    ) -> EvaluationAttemptBatch[StructuredCandidateT, ObservationPayload]:
        """Run one sampled episode from its authoritative RNG snapshot."""
        runtime = prepare_structured_request_local_runtime(
            problem=problem,
            episode=episode,
            runner=runner,
        )
        random_state_snapshot = episode.random_state_snapshot
        if random_state_snapshot is None:
            context = runtime.proposal_context(proposal_index=0)
            if context is None or context.enabled:
                msg = (
                    "stochastic request-local episodes require a random-state snapshot"
                )
                raise ValueError(msg)
            return self._evaluate_original_proposal(
                runtime=runtime,
                proposal=episode.request.proposal,
                proposal_evaluation_spec=(episode.request.proposal_evaluation_spec),
            )
        return self._optimize_proposal(
            runtime=runtime,
            proposal_index=0,
            proposal=episode.request.proposal,
            random_state=random_state_snapshot.materialize(),
            reserved_count=0,
        )

    @override
    def run(
        self,
        query: ProposalBatchQuery[BoundaryT, StructuredCandidateT, ObservationPayload],
        runner: Callable[
            [ProposalBatchQuery[BoundaryT, StructuredCandidateT, ObservationPayload]],
            EvaluationAttemptBatch[StructuredCandidateT, ObservationPayload],
        ],
    ) -> EvaluationAttemptBatch[StructuredCandidateT, ObservationPayload]:
        """Run sampled local search for each proposal in a batch.

        Parameters
        ----------
        query : ProposalBatchQuery[BoundaryT, StructuredCandidateT, ObservationPayload]
            Proposal batch and evaluation context to optimize.
        runner : Callable[[ProposalBatchQuery[BoundaryT, StructuredCandidateT, ObservationPayload]], EvaluationAttemptBatch[StructuredCandidateT, ObservationPayload]]
            Evaluator runner used to score sampled neighbors.

        Returns
        -------
        EvaluationAttemptBatch[StructuredCandidateT, ObservationPayload]
            Locally improved top-level attempts with inner failures summarized in diagnostics.
        """
        runtime: PreparedStructuredLocalSearchRuntime[
            BoundaryT,
            StructuredCandidateT,
        ] = prepare_structured_local_search_runtime(
            query=query,
            runner=runner,
        )

        def optimize_batch(
            random_state: np.random.RandomState,
        ) -> EvaluationAttemptBatch[StructuredCandidateT, ObservationPayload]:
            return EvaluationAttemptBatch[
                StructuredCandidateT,
                ObservationPayload,
            ].concatenate(
                tuple(
                    self._optimize_proposal(
                        runtime=runtime,
                        proposal_index=proposal_index,
                        proposal=proposal,
                        random_state=random_state,
                        reserved_count=len(query.proposals) - proposal_index - 1,
                    )
                    for proposal_index, proposal in enumerate(query.proposals)
                )
            )

        attempts, next_random_state_snapshot = self._random_state_snapshot.advance(
            optimize_batch,
        )
        object.__setattr__(
            self,
            "_random_state_snapshot",
            next_random_state_snapshot,
        )
        return attempts
