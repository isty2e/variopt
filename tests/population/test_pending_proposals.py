"""Proposal identity survives transport but not a change of search point."""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import TypeVar

import numpy as np
import pytest
from typing_extensions import override

from variopt import EvaluationRequest, Observation, Problem, Proposal, Study
from variopt.algorithms.population.csa import (
    CSAOptimizer,
    CSAPerturbationSchedule,
    CSAPerturbationSpec,
    CSAProfile,
)
from variopt.algorithms.population.ga import GeneticAlgorithmOptimizer
from variopt.diversity import DiversityMetric
from variopt.evaluators import JoblibEvaluator, SequentialEvaluator
from variopt.execution import SYNC_BATCH_EXECUTION_MODEL
from variopt.methods import RunMethod
from variopt.operators import VariationOperator
from variopt.spaces import SearchSpace


@dataclass(frozen=True)
class Point:
    zone: int = field(compare=False)
    label: str

    def __reduce__(self) -> tuple[type["Point"], tuple[int, str]]:
        return Point, (self.zone, "transported")


class ZoneSpace(SearchSpace[Point, Point]):
    @override
    def normalize(self, raw_candidate: Point) -> Point:
        self.validate(raw_candidate)
        return raw_candidate

    @override
    def validate(self, candidate: Point) -> None:
        if candidate.zone < 0:
            raise ValueError("negative zone")

    @override
    def sample(self, random_state: np.random.RandomState) -> Point:
        return Point(int(random_state.randint(10)), "issued")

    @override
    def candidates_equal(self, left_candidate: Point, right_candidate: Point) -> bool:
        return left_candidate.zone == right_candidate.zone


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
    optimizer: RunMethod[StateT, Proposal[Point], Observation[Point]],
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
