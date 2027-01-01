"""Proposal identity survives transport but not a change of search point."""

from collections.abc import Sequence
from dataclasses import replace
from typing import TypeVar

import numpy as np
import pytest
from typing_extensions import override

from tests.problem_artifact_support import Point, ZoneSpace
from variopt import (
    CandidateRefinement,
    EvaluationAttemptBatch,
    EvaluationRequest,
    IntegerSpace,
    Observation,
    Problem,
    Study,
)
from variopt.algorithms.population import DifferentialEvolutionOptimizer
from variopt.algorithms.population.csa import (
    CSAOptimizer,
    CSAPerturbationSchedule,
    CSAPerturbationSpec,
    CSAProfile,
    RandomResetMutation,
)
from variopt.algorithms.population.ga import GeneticAlgorithmOptimizer
from variopt.artifacts import EvaluationSuccess
from variopt.diversity import DiversityMetric
from variopt.evaluators import JoblibEvaluator, SequentialEvaluator
from variopt.execution import SYNC_BATCH_EXECUTION_MODEL
from variopt.methods import RunMethod
from variopt.operators import VariationOperator


class CopyParent(VariationOperator[Point]):
    @property
    @override
    def arity(self) -> int:
        return 1

    @override
    def apply(
        self, parents: Sequence[Point], random_state: np.random.RandomState
    ) -> Point:
        return parents[0]


class ZoneDistance(DiversityMetric[Point]):
    @override
    def distance(self, left: Point, right: Point) -> float:
        return float(abs(left.zone - right.zone))


def zone(point: Point) -> float:
    return float(point.zone)


StateT = TypeVar("StateT")


@pytest.mark.parametrize(
    "optimizer",
    [
        GeneticAlgorithmOptimizer(
            space=ZoneSpace(),
            population_size=4,
            mutation_operator=CopyParent(),
            random_state=13,
        ),
        CSAOptimizer(
            space=ZoneSpace(),
            bank_capacity=8,
            diversity_metric=ZoneDistance(),
            profile=CSAProfile(
                seed_count=3,
                perturbation_schedule=CSAPerturbationSchedule(
                    regular_family=(
                        CSAPerturbationSpec(operator=CopyParent(), count=1),
                    )
                ),
            ),
            random_state=13,
        ),
    ],
)
def test_population_feedback_uses_space_identity(
    optimizer: RunMethod[StateT, Point, Observation[Point]],
) -> None:
    problem = Problem(space=ZoneSpace(), objective=zone)
    proposals, state = optimizer.ask(optimizer.create_initial_state(), batch_size=1)
    (proposal,) = proposals
    wrong = replace(
        proposal,
        candidate=replace(proposal.candidate, zone=proposal.candidate.zone + 1),
    )
    assert wrong == proposal
    evaluator = SequentialEvaluator[Point, Point]()
    (observation,) = evaluator.evaluate(problem, (EvaluationRequest(proposal=wrong),))
    with pytest.raises(ValueError, match="pending proposal"):
        optimizer.tell(state, (observation.observation,))

    report, _ = Study(
        problem=problem,
        run_method=optimizer,
        evaluator=JoblibEvaluator[Point, Point](n_jobs=2, backend="loky"),
    ).run(max_evaluations=4, batch_size=4, execution_model=SYNC_BATCH_EXECUTION_MODEL)
    assert [record.score for record in report.records] == [2, 0, 0, 6]
    assert all(record.candidate.label == "transported" for record in report.records)


def same_decade(left_candidate: int, right_candidate: int) -> bool:
    return left_candidate // 10 == right_candidate // 10


@pytest.mark.parametrize(
    "optimizer",
    [
        CSAOptimizer.from_space_defaults(
            space=IntegerSpace(0, 99), bank_capacity=8, random_state=3
        ),
        GeneticAlgorithmOptimizer(
            space=IntegerSpace(0, 99),
            population_size=4,
            mutation_operator=RandomResetMutation(space=IntegerSpace(0, 99)),
            random_state=3,
        ),
        DifferentialEvolutionOptimizer(
            space=IntegerSpace(0, 99), population_size=4, random_state=3
        ),
    ],
)
def test_manual_feedback_uses_optimizer_equality_before_projection(
    optimizer: RunMethod[StateT, int, Observation[int]],
) -> None:
    (proposal,), pending = optimizer.ask(optimizer.create_initial_state())
    issued = EvaluationRequest(proposal=proposal)
    other = issued.at_candidate(issued.candidate ^ 1)
    assert same_decade(issued.candidate, other.candidate)

    def feedback(
        source: int, target: EvaluationRequest[int], observed: int
    ) -> EvaluationAttemptBatch[int, Observation[int]]:
        success = EvaluationSuccess(
            request=target,
            payload=Observation(
                request=target, candidate=observed, value=1.0, score=1.0
            ),
            refinement=CandidateRefinement(
                source_candidate=source,
                refined_candidate=target.candidate,
                changed_leaf_paths=((),),
            ),
            candidate_equal=same_decade,
        )
        return EvaluationAttemptBatch(attempts=(success,))

    # The producer considers both points equal. The optimizer does not.
    with pytest.raises(ValueError, match="pending proposal"):
        optimizer.tell_attempts(
            pending, feedback(other.candidate, issued, issued.candidate)
        )
    with pytest.raises(ValueError, match="payload candidate"):
        optimizer.tell_attempts(
            pending, feedback(issued.candidate, issued, other.candidate)
        )

    actual = optimizer.tell_attempts(
        pending, feedback(issued.candidate, other, other.candidate)
    )
    expected = optimizer.tell(
        pending,
        (Observation(request=issued, candidate=other.candidate, value=1.0, score=1.0),),
    )
    assert actual == expected
