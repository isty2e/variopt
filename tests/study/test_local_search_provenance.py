"""Local probes can themselves transform a candidate before evaluation."""

from collections.abc import Sequence
from dataclasses import replace
from typing import Generic, TypeVar

import pytest
from typing_extensions import override

from variopt import (
    CandidateRefinement,
    EvaluationAttemptBatch,
    EvaluationRequest,
    IntegerSpace,
    Observation,
    Problem,
    Proposal,
    RealSpace,
    RunExecutionFailed,
    RunMethod,
    Study,
    TupleSpace,
)
from variopt.algorithms.local_search import (
    ScipyMinimizeKernel,
    StructuredHillClimbKernel,
    StructuredIteratedLocalSearchKernel,
    StructuredScheduledLocalSearchKernel,
    StructuredStochasticNeighborhoodKernel,
    StructuredVariableNeighborhoodKernel,
)
from variopt.artifacts import (
    EvaluationSuccess,
    ObservationPayload,
    ProposalEvaluationSpec,
)
from variopt.evaluators import SequentialEvaluator
from variopt.execution import ExecutionResources
from variopt.kernel import ProposalLocalSearchContext, RequestLocalEpisodeKernel
from variopt.spaces import LeafPath
from variopt.spaces.types import SpaceBoundaryValue, SpaceCandidateValue

CandidateT = TypeVar("CandidateT")
BoundaryT = TypeVar("BoundaryT")


class SingleProposal(RunMethod[bool, Proposal[CandidateT], Observation[CandidateT]]):
    def __init__(self, point: CandidateT, enabled: bool = True) -> None:
        self.point = point
        self.enabled = enabled
        self.spec = ProposalEvaluationSpec()

    @override
    def create_initial_state(self) -> bool:
        return False

    @override
    def is_exhausted(self, state: bool) -> bool:
        return state

    @override
    def ask(
        self, state: bool, batch_size: int = 1
    ) -> tuple[tuple[Proposal[CandidateT], ...], bool]:
        return (Proposal(candidate=self.point, proposal_id="outer"),), True

    @override
    def tell(
        self, state: bool, observations: Sequence[Observation[CandidateT]]
    ) -> bool:
        (observation,) = observations
        assert observation.proposal == Proposal(
            candidate=self.point, proposal_id="outer"
        )
        assert observation.proposal_evaluation_spec is self.spec
        return state

    @override
    def proposal_kernel_hints(
        self, state: bool, proposals: Sequence[Proposal[CandidateT]]
    ) -> tuple[ProposalLocalSearchContext, ...]:
        return (ProposalLocalSearchContext(enabled=self.enabled),)

    @override
    def proposal_evaluation_specs(
        self, state: bool, proposals: Sequence[Proposal[CandidateT]]
    ) -> tuple[ProposalEvaluationSpec, ...]:
        return (self.spec,)


class TransformProbe(Generic[BoundaryT, CandidateT]):
    """Transform one probe and tag the individual payloads with distinct timings."""

    def __init__(self, index: int, refinement: CandidateRefinement[CandidateT]) -> None:
        self.index = index
        self.refinement = refinement
        self.issued: list[CandidateT] = []
        self.results: list[EvaluationSuccess[CandidateT, ObservationPayload]] = []
        self.delegate = SequentialEvaluator[BoundaryT, CandidateT]()

    def execution_resources(self) -> ExecutionResources:
        return self.delegate.execution_resources()

    def evaluate_attempts(
        self,
        problem: Problem[BoundaryT, CandidateT, ObservationPayload],
        requests: Sequence[EvaluationRequest[CandidateT]],
    ) -> EvaluationAttemptBatch[CandidateT, ObservationPayload]:
        (request,) = requests
        refinement = self.refinement if len(self.issued) == self.index else None
        self.issued.append(request.candidate)
        if refinement is not None:
            request = replace(
                request,
                proposal=replace(
                    request.proposal, candidate=refinement.refined_candidate
                ),
            )
        (success,) = self.delegate.evaluate_attempts(problem, (request,)).successes
        timed = replace(
            success,
            payload=replace(success.payload, elapsed_seconds=len(self.issued) / 8),
            refinement=refinement,
        )
        self.results.append(timed)
        return EvaluationAttemptBatch(attempts=(timed,))


@pytest.mark.parametrize(
    "kernel",
    [
        StructuredHillClimbKernel(),
        StructuredScheduledLocalSearchKernel(),
        StructuredStochasticNeighborhoodKernel(random_state=1),
        StructuredIteratedLocalSearchKernel(random_state=1),
        StructuredVariableNeighborhoodKernel(random_state=1),
    ],
)
@pytest.mark.parametrize("enabled, paths", [(False, ((),)), (True, ()), (True, None)])
def test_structured_search_preserves_initial_evaluation(
    kernel: RequestLocalEpisodeKernel[int, int, ObservationPayload],
    enabled: bool,
    paths: tuple[LeafPath, ...] | None,
) -> None:
    refinement = CandidateRefinement(
        source_candidate=7, refined_candidate=5, changed_leaf_paths=paths
    )
    evaluator = TransformProbe[int, int](0, refinement)
    study = Study(
        problem=Problem(space=IntegerSpace(0, 10), objective=lambda x: float(x * x)),
        run_method=SingleProposal(7, enabled),
        evaluator=evaluator,
        kernel=kernel,
    )
    report, _ = study.run(max_evaluations=1)
    (success,) = report.successes
    assert success.candidate == 5
    assert success.refinement is refinement
    assert success.payload.score == 25
    assert success.payload.elapsed_seconds == 0.125
    assert success.kernel_diagnostics is not None
    assert success.evaluation_count == 1


@pytest.mark.parametrize("enabled", [False, True])
def test_scipy_preserves_initial_evaluation(enabled: bool) -> None:
    refinement = CandidateRefinement(
        source_candidate=7.0, refined_candidate=5.0, changed_leaf_paths=()
    )
    evaluator = TransformProbe[float | int, float](0, refinement)
    study = Study(
        problem=Problem(space=RealSpace(0.0, 10.0), objective=lambda x: x * x),
        run_method=SingleProposal(7.0, enabled),
        evaluator=evaluator,
        kernel=ScipyMinimizeKernel(),
    )
    result, _ = study.optimize(max_evaluations=1)
    (success,) = result.successes
    assert success.candidate == 5.0
    assert success.refinement is refinement
    assert success.payload == evaluator.results[0].payload
    assert success.evaluation_count == 1


def test_search_keeps_selected_probe_timing_but_charges_all_probes() -> None:
    refinement = CandidateRefinement(
        source_candidate=7, refined_candidate=5, changed_leaf_paths=None
    )
    evaluator = TransformProbe[int, int](0, refinement)
    study = Study(
        problem=Problem(space=IntegerSpace(0, 10), objective=lambda x: 1.0),
        run_method=SingleProposal(7),
        evaluator=evaluator,
        kernel=StructuredHillClimbKernel(),
    )
    report, _ = study.run(max_evaluations=3)
    (success,) = report.successes
    assert evaluator.issued == [7, 4, 6]
    assert success.refinement is refinement
    assert success.payload.elapsed_seconds == 0.125
    assert success.evaluation_count == report.evaluation_count == 3


def test_evaluated_point_matching_probe_cannot_hide_a_false_source() -> None:
    evaluator = TransformProbe[int, int](
        1,
        CandidateRefinement(
            source_candidate=8,
            refined_candidate=6,
            changed_leaf_paths=None,
        ),
    )
    study = Study(
        problem=Problem(space=IntegerSpace(0, 10), objective=float),
        run_method=SingleProposal(7),
        evaluator=evaluator,
        kernel=StructuredHillClimbKernel(),
    )
    with pytest.raises(RunExecutionFailed, match="input request order"):
        study.run(max_evaluations=2)
    assert evaluator.issued == [7, 6]


@pytest.mark.parametrize(
    "target, inner, outer",
    [
        ((0, 1), ((0,), (1,)), ((1,),)),
        ((1, 1), (), ((0,), (1,))),
    ],
)
def test_composed_refinement_reports_net_changes_only(
    target: tuple[int, int],
    inner: tuple[LeafPath, ...],
    outer: tuple[LeafPath, ...],
) -> None:
    evaluator = TransformProbe[
        Sequence[SpaceBoundaryValue], tuple[SpaceCandidateValue, ...]
    ](
        1,
        CandidateRefinement(
            source_candidate=(1, 0), refined_candidate=target, changed_leaf_paths=inner
        ),
    )
    study = Study(
        problem=Problem(
            space=TupleSpace(IntegerSpace(0, 1), IntegerSpace(0, 1)),
            objective=lambda x: -float(x[1] == 1),
        ),
        run_method=SingleProposal[tuple[SpaceCandidateValue, ...]]((0, 0)),
        evaluator=evaluator,
        kernel=StructuredHillClimbKernel(max_steps=1),
    )
    report, _ = study.run(max_evaluations=2)
    (success,) = report.successes
    assert evaluator.issued == [(0, 0), (1, 0)]
    assert evaluator.results[1].proposal_id is None
    assert success.proposal_id == "outer"
    assert success.refinement == CandidateRefinement(
        source_candidate=(0, 0),
        refined_candidate=target,
        changed_leaf_paths=outer,
    )
    assert success.payload.elapsed_seconds == 0.25
    assert success.evaluation_count == 2
