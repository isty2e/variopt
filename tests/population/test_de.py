"""Tests for the native differential-evolution optimizer."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from math import exp, inf, log, nan
from typing import TypeVar

import numpy as np
import pytest
from typing_extensions import override

from variopt import (
    ArraySpace,
    CategoricalSpace,
    EvaluationAttemptBatch,
    EvaluationFailure,
    EvaluationRequest,
    IntegerSpace,
    Objective,
    Observation,
    Problem,
    Proposal,
    RealSpace,
    RunExecutionFailed,
    Study,
    UnsupportedEvaluationFailureError,
)
from variopt.algorithms.population.csa import DifferentialEvolutionVariation
from variopt.algorithms.population.de import (
    DEProfile,
    DifferentialEvolutionOptimizer,
)
from variopt.algorithms.population.de.variation import differential_evolution_variation
from variopt.evaluators import SequentialEvaluator
from variopt.randomness import RandomStateSnapshot
from variopt.sampling import CandidateSampler
from variopt.spaces import (
    LeafPath,
    PermutationSpace,
    StructuredLeafSpace,
    StructuredSearchSpace,
    TupleSpace,
)
from variopt.spaces.types import SpaceBoundaryValue, SpaceCandidateValue

CandidateT = TypeVar("CandidateT")
NumericLeafT = TypeVar("NumericLeafT", int, float)
ConditionalNumericCandidate = tuple[int, int]


def _requests(
    proposals: Sequence[Proposal[CandidateT]],
) -> tuple[EvaluationRequest[CandidateT], ...]:
    """Lower proposal fixtures into canonical evaluation requests."""
    return tuple(EvaluationRequest(proposal=proposal) for proposal in proposals)


@dataclass(frozen=True)
class ConditionalNumericPairSpace(
    StructuredSearchSpace[ConditionalNumericCandidate, ConditionalNumericCandidate],
):
    """Test-only numeric structured space with candidate-conditioned topology."""

    head_space: IntegerSpace
    tail_space: IntegerSpace

    @override
    def normalize(
        self,
        raw_candidate: ConditionalNumericCandidate,
    ) -> ConditionalNumericCandidate:
        return (
            self.head_space.normalize(raw_candidate[0]),
            self.tail_space.normalize(raw_candidate[1]),
        )

    @override
    def validate(self, candidate: ConditionalNumericCandidate) -> None:
        self.head_space.validate(candidate[0])
        self.tail_space.validate(candidate[1])

    @override
    def sample(
        self, random_state: np.random.RandomState
    ) -> ConditionalNumericCandidate:
        return (
            self.head_space.sample(random_state),
            self.tail_space.sample(random_state),
        )

    @override
    def leaf_paths(self) -> tuple[LeafPath, ...]:
        return (("head",), ("tail",))

    @override
    def has_static_topology(self) -> bool:
        return False

    @override
    def active_leaf_paths(
        self,
        candidate: ConditionalNumericCandidate,
    ) -> tuple[LeafPath, ...]:
        self.validate(candidate)
        if candidate[0] > 0:
            return (("head",), ("tail",))
        return (("head",),)

    @override
    def leaf_space_at_path(self, path: LeafPath) -> StructuredLeafSpace:
        if path == ("head",):
            return self.head_space
        if path == ("tail",):
            return self.tail_space
        msg = f"invalid conditional numeric pair path: {path!r}"
        raise TypeError(msg)

    @override
    def leaf_value_at_path(
        self,
        candidate: ConditionalNumericCandidate,
        path: LeafPath,
    ) -> SpaceCandidateValue:
        self.validate(candidate)
        if path == ("head",):
            return candidate[0]
        if path == ("tail",):
            return candidate[1]
        msg = f"invalid conditional numeric pair path: {path!r}"
        raise TypeError(msg)

    @override
    def replace_leaf_values(
        self,
        candidate: ConditionalNumericCandidate,
        replacements: Mapping[LeafPath, SpaceCandidateValue],
    ) -> ConditionalNumericCandidate:
        self.validate(candidate)
        head_value = candidate[0]
        tail_value = candidate[1]
        if ("head",) in replacements:
            replacement = replacements[("head",)]
            if type(replacement) is not int:
                msg = "conditional numeric head replacement must be a canonical integer"
                raise TypeError(msg)
            head_value = self.head_space.normalize(replacement)
        if ("tail",) in replacements:
            replacement = replacements[("tail",)]
            if type(replacement) is not int:
                msg = "conditional numeric tail replacement must be a canonical integer"
                raise TypeError(msg)
            tail_value = self.tail_space.normalize(replacement)
        return (head_value, tail_value)


class SquareObjective(Objective[int]):
    """Quadratic integer objective with a minimum at zero."""

    @override
    def evaluate(self, candidate: int) -> float:
        return float(candidate * candidate)


class CyclingIntegerSampler(CandidateSampler[int]):
    """Test-only sampler that yields a fixed integer sequence."""

    values: tuple[int, ...]
    index: int

    def __init__(self, values: Sequence[int]) -> None:
        self.values = tuple(values)
        self.index = 0

    @override
    def sample(self, random_state: np.random.RandomState) -> int:
        _ = random_state
        value = self.values[self.index % len(self.values)]
        self.index += 1
        return value


class RecordingDecadeObjective(Objective[tuple[float, ...]]):
    """Quadratic objective over one coordinate transform that records candidates."""

    to_coordinate: bool
    candidates: list[tuple[float, ...]]

    def __init__(self, *, to_coordinate: bool) -> None:
        self.to_coordinate = to_coordinate
        self.candidates = []

    @override
    def evaluate(self, candidate: tuple[float, ...]) -> float:
        self.candidates.append(candidate)
        coordinates = (
            tuple(log(value) for value in candidate)
            if self.to_coordinate
            else candidate
        )
        return float(sum((coordinate + 7.0) ** 2 for coordinate in coordinates))


@dataclass(frozen=True)
class CountingIntegerArraySpace(ArraySpace[int, int]):
    """Track whole-candidate checks without changing the domain."""

    validation_calls: list[tuple[int, ...]] = field(
        default_factory=list, init=False, compare=False
    )

    @override
    def validate(self, candidate: tuple[int, ...]) -> None:
        super().validate(candidate)
        self.validation_calls.append(candidate)


def _single_leaf_donor(
    space: ArraySpace[NumericLeafT, NumericLeafT],
    *,
    base: NumericLeafT,
    first: NumericLeafT,
    second: NumericLeafT,
    mutation_factor: float,
) -> NumericLeafT:
    """Return the donor of a one-leaf array space, which crossover must select."""
    child = differential_evolution_variation(
        space=space,
        target_parent=(base,),
        base_parent=(base,),
        differential_parent_a=(first,),
        differential_parent_b=(second,),
        mutation_factor=mutation_factor,
        recombination_probability=0.0,
        n_cross=1,
        random_state=np.random.RandomState(0),
    )
    return child[0]


class LevelBesideOrderObjective(Objective[tuple[SpaceCandidateValue, ...]]):
    """Cost of an integer level stored beside a permutation, recording candidates."""

    def __init__(self) -> None:
        self.evaluated: list[tuple[SpaceCandidateValue, ...]] = []

    @override
    def evaluate(self, candidate: tuple[SpaceCandidateValue, ...]) -> float:
        self.evaluated.append(candidate)
        level = candidate[0]
        assert isinstance(level, int)

        return float(level)


class DifferentialEvolutionOptimizerTests:
    """Regression tests for the native DE optimizer."""

    def test_profile_rejects_invalid_fields(self) -> None:
        with pytest.raises(
            ValueError, match="mutation_range low must not exceed mutation_range high"
        ):
            _ = DEProfile(mutation_range=(1.0, 0.5))

        with pytest.raises(ValueError, match="mutation_range low must be non-negative"):
            _ = DEProfile(mutation_range=(-0.1, 0.5))

        with pytest.raises(
            ValueError, match="recombination_probability must be between 0.0 and 1.0"
        ):
            _ = DEProfile(recombination_probability=1.5)

        with pytest.raises(ValueError, match="n_cross must be positive"):
            _ = DEProfile(n_cross=0)

    def test_optimizer_rejects_invalid_space_and_shape(self) -> None:
        with pytest.raises(
            ValueError,
            match="population_size must be at least 4 for differential evolution",
        ):
            _ = DifferentialEvolutionOptimizer(
                space=IntegerSpace(0, 10),
                population_size=3,
            )

        with pytest.raises(
            TypeError,
            match="space must contain only numeric leaves for differential evolution",
        ):
            _ = DifferentialEvolutionOptimizer(
                space=CategoricalSpace(("a", "b")),
                population_size=4,
            )

        with pytest.raises(
            ValueError, match="n_cross must not exceed the number of editable leaves"
        ):
            _ = DifferentialEvolutionOptimizer(
                space=IntegerSpace(0, 10),
                population_size=4,
                profile=DEProfile(n_cross=2),
            )

        with pytest.raises(TypeError, match="static topology"):
            _ = DifferentialEvolutionOptimizer(
                space=ConditionalNumericPairSpace(
                    head_space=IntegerSpace(0, 10),
                    tail_space=IntegerSpace(0, 10),
                ),
                population_size=4,
            )

    @pytest.mark.parametrize(
        "mutation_range",
        [
            (0.5, inf),
            (inf, inf),
            (nan, 1.0),
            (0.5, nan),
            (nan, nan),
        ],
    )
    def test_non_finite_mutation_range_is_rejected(
        self,
        mutation_range: tuple[float, float],
    ) -> None:
        with pytest.raises(ValueError, match="mutation_range bounds must be finite"):
            _ = DEProfile(mutation_range=mutation_range)

        with pytest.raises(ValueError, match="mutation_range bounds must be finite"):
            _ = DifferentialEvolutionVariation(
                space=RealSpace(0.0, 1.0),
                mutation_range=mutation_range,
            )

    def test_optimizer_rejects_permutation_positions(self) -> None:
        with pytest.raises(TypeError, match="PermutationSpace positions"):
            _ = DifferentialEvolutionOptimizer(
                space=PermutationSpace(5),
                population_size=4,
            )

        with pytest.raises(TypeError, match="PermutationSpace positions"):
            _ = DifferentialEvolutionOptimizer(
                space=TupleSpace(IntegerSpace(0, 10), PermutationSpace(5)),
                population_size=4,
            )

    def test_optimizer_runs_with_one_position_permutation(self) -> None:
        space = TupleSpace(IntegerSpace(0, 10), PermutationSpace(1))
        objective = LevelBesideOrderObjective()
        study = Study(
            problem=Problem(space=space, objective=objective),
            run_method=DifferentialEvolutionOptimizer(
                space=space,
                population_size=4,
                random_state=0,
            ),
            evaluator=SequentialEvaluator[
                Sequence[SpaceBoundaryValue],
                tuple[SpaceCandidateValue, ...],
            ](),
        )

        result, _ = study.optimize(max_evaluations=24)

        assert result.best_observation is not None
        assert len(objective.evaluated) == 24
        assert all(candidate[1] == (0,) for candidate in objective.evaluated)

    def test_csa_operator_rejects_permutation_positions(self) -> None:
        with pytest.raises(TypeError, match="PermutationSpace positions"):
            _ = DifferentialEvolutionVariation(space=PermutationSpace(5))

        with pytest.raises(TypeError, match="PermutationSpace positions"):
            _ = DifferentialEvolutionVariation(
                space=ArraySpace(PermutationSpace(3), length=2),
            )

    def test_optimizer_buffers_initial_population_across_batches(self) -> None:
        optimizer = DifferentialEvolutionOptimizer(
            space=IntegerSpace(0, 10),
            population_size=4,
            sampler=CyclingIntegerSampler((5, 4, 3, 2)),
            random_state=0,
        )
        problem = Problem(space=IntegerSpace(0, 10), objective=SquareObjective())
        evaluator = SequentialEvaluator[int, int]()

        state = optimizer.create_initial_state()
        proposals, state = optimizer.ask(state, batch_size=2)
        outcomes = evaluator.evaluate(problem, _requests(proposals))
        state = optimizer.tell(
            state, tuple(outcome.observation for outcome in outcomes)
        )

        assert len(state.population) == 0
        assert tuple(
            evaluation.member.candidate for evaluation in state.buffered_evaluations
        ) == (5, 4)

        proposals, state = optimizer.ask(state, batch_size=2)
        outcomes = evaluator.evaluate(problem, _requests(proposals))
        state = optimizer.tell(
            state, tuple(outcome.observation for outcome in outcomes)
        )

        assert tuple(member.candidate for member in state.population) == (5, 4, 3, 2)
        assert len(state.buffered_evaluations) == 0

    def test_optimizer_rejects_failure_attempts_without_consuming_pending(self) -> None:
        optimizer = DifferentialEvolutionOptimizer(
            space=IntegerSpace(0, 10),
            population_size=4,
            sampler=CyclingIntegerSampler((5, 4, 3, 2)),
            random_state=0,
        )
        state = optimizer.create_initial_state()
        proposals, state = optimizer.ask(state, batch_size=1)
        request = EvaluationRequest(proposal=proposals[0])
        failure = EvaluationFailure[int].from_exception(
            request=request,
            exception=ValueError("failed"),
        )
        attempts: EvaluationAttemptBatch[int, Observation[int]] = (
            EvaluationAttemptBatch(
                attempts=(failure,),
            )
        )

        with pytest.raises(UnsupportedEvaluationFailureError):
            _ = optimizer.tell_attempts(state, attempts)

        assert (
            tuple(
                pending_evaluation.proposal
                for pending_evaluation in state.pending_evaluations
            )
            == proposals
        )

    def test_optimizer_replaces_targets_only_when_trials_improve(self) -> None:
        optimizer = DifferentialEvolutionOptimizer(
            space=IntegerSpace(0, 10),
            population_size=4,
            profile=DEProfile(
                mutation_range=(1.0, 1.0),
                recombination_probability=1.0,
                n_cross=1,
            ),
            sampler=CyclingIntegerSampler((9, 7, 5, 3)),
            random_state=0,
        )
        problem = Problem(space=IntegerSpace(0, 10), objective=SquareObjective())
        evaluator = SequentialEvaluator[int, int]()

        state = optimizer.create_initial_state()
        proposals, state = optimizer.ask(state, batch_size=4)
        outcomes = evaluator.evaluate(problem, _requests(proposals))
        state = optimizer.tell(
            state, tuple(outcome.observation for outcome in outcomes)
        )
        initial_population = state.population

        proposals, state = optimizer.ask(state, batch_size=2)
        outcomes = evaluator.evaluate(problem, _requests(proposals))
        state = optimizer.tell(
            state, tuple(outcome.observation for outcome in outcomes)
        )
        assert len(state.population) == 4

        proposals, state = optimizer.ask(state, batch_size=2)
        outcomes = evaluator.evaluate(problem, _requests(proposals))
        state = optimizer.tell(
            state, tuple(outcome.observation for outcome in outcomes)
        )

        assert state.generation_index == 1
        assert len(state.population) == 4
        assert all(
            member.score <= initial_member.score
            for member, initial_member in zip(
                state.population,
                initial_population,
                strict=True,
            )
        )

    def test_optimizer_is_deterministic_for_one_seed(self) -> None:
        optimizer_a = DifferentialEvolutionOptimizer(
            space=IntegerSpace(0, 10),
            population_size=4,
            sampler=CyclingIntegerSampler((9, 7, 5, 3)),
            random_state=17,
        )
        optimizer_b = DifferentialEvolutionOptimizer(
            space=IntegerSpace(0, 10),
            population_size=4,
            sampler=CyclingIntegerSampler((9, 7, 5, 3)),
            random_state=17,
        )
        problem = Problem(space=IntegerSpace(0, 10), objective=SquareObjective())
        evaluator = SequentialEvaluator[int, int]()

        state_a = optimizer_a.create_initial_state()
        state_b = optimizer_b.create_initial_state()

        proposals_a, state_a = optimizer_a.ask(state_a, batch_size=4)
        proposals_b, state_b = optimizer_b.ask(state_b, batch_size=4)
        assert tuple(proposal.candidate for proposal in proposals_a) == tuple(
            proposal.candidate for proposal in proposals_b
        )

        outcomes_a = evaluator.evaluate(problem, _requests(proposals_a))
        outcomes_b = evaluator.evaluate(problem, _requests(proposals_b))
        state_a = optimizer_a.tell(
            state_a, tuple(outcome.observation for outcome in outcomes_a)
        )
        state_b = optimizer_b.tell(
            state_b, tuple(outcome.observation for outcome in outcomes_b)
        )

        proposals_a, state_a = optimizer_a.ask(state_a, batch_size=4)
        proposals_b, state_b = optimizer_b.ask(state_b, batch_size=4)
        assert tuple(proposal.candidate for proposal in proposals_a) == tuple(
            proposal.candidate for proposal in proposals_b
        )


class DifferentialEvolutionParentValidationTests:
    def test_duplicate_members_are_checked_once_per_slot_and_generation(self) -> None:
        space = CountingIntegerArraySpace(IntegerSpace(2, 2), length=2)
        optimizer = DifferentialEvolutionOptimizer(
            space=space, population_size=4, random_state=0
        )
        study = Study(
            problem=Problem(space=space, objective=sum),
            run_method=optimizer,
            evaluator=SequentialEvaluator(),
        )
        _, state = study.optimize(max_evaluations=4, batch_size=4)

        for batch_size, validation_count in ((1, 8), (3, 0), (1, 8)):
            space.validation_calls.clear()
            proposals, state = optimizer.ask(state, batch_size=batch_size)

            # Each new generation checks four parent slots and four trials.
            assert space.validation_calls == [(2, 2)] * validation_count
            assert len(proposals) == batch_size

            state = optimizer.tell(
                state,
                tuple(
                    Observation(
                        proposal=proposal,
                        candidate=proposal.candidate,
                        value=4.0,
                        score=4.0,
                    )
                    for proposal in proposals
                ),
            )

    def test_invalid_parent_is_rejected_in_first_use_order(self) -> None:
        space = ArraySpace(IntegerSpace(0, 10), length=2)
        optimizer = DifferentialEvolutionOptimizer(
            space=space, population_size=4, random_state=0
        )
        study = Study(
            problem=Problem(space=space, objective=sum),
            run_method=optimizer,
            evaluator=SequentialEvaluator(),
        )
        _, state = study.optimize(max_evaluations=4, batch_size=4)
        first, second, third, fourth = state.population
        invalid_state = replace(
            state,
            # Seed 0 picks slot 3 before slot 1 after validating the target.
            random_state=RandomStateSnapshot.from_seed(0),
            population=(
                first,
                replace(second, candidate=(11, 0)),
                third,
                replace(fourth, candidate=(0,)),
            ),
        )

        with pytest.raises(ValueError, match="array candidate length"):
            _ = optimizer.ask(invalid_state, batch_size=1)

        with pytest.raises(RunExecutionFailed, match="array candidate length") as error:
            _ = study.optimize(max_evaluations=1, initial_state=invalid_state)

        assert isinstance(error.value.cause, ValueError)
        assert error.value.partial_report.evaluation_count == 0
        assert error.value.partial_state is invalid_state

    def test_public_variation_still_rejects_invalid_parents(self) -> None:
        operator = DifferentialEvolutionVariation(
            space=IntegerSpace(0, 10), mutation_range=(0.0, 0.0)
        )

        with pytest.raises(ValueError, match="outside the declared bounds"):
            _ = operator.apply((1, 2, 11, 4), np.random.RandomState(0))


class DifferentialEvolutionLogScaleTests:
    """Donor arithmetic on log-scaled leaves runs in log coordinates."""

    def test_log_scaled_real_donor_adds_differences_in_log_coordinates(self) -> None:
        space = ArraySpace(RealSpace(1e-6, 1.0, scale="log"), length=1)

        donor = _single_leaf_donor(
            space,
            base=1e-3,
            first=1e-2,
            second=1e-4,
            mutation_factor=0.5,
        )

        assert donor == pytest.approx(1e-2, rel=1e-12)

    def test_log_scaled_integer_donor_adds_differences_in_log_coordinates(self) -> None:
        space = ArraySpace(IntegerSpace(1, 1024, scale="log"), length=1)

        donor = _single_leaf_donor(
            space,
            base=4,
            first=64,
            second=8,
            mutation_factor=1.0,
        )

        assert donor == 32

    @pytest.mark.parametrize("mutation_factor", [3.0, 1e300])
    @pytest.mark.parametrize(
        ("space", "low", "high"),
        [
            (ArraySpace(RealSpace(1e-6, 1.0, scale="log"), length=1), 1e-6, 1.0),
            (ArraySpace(IntegerSpace(1, 1024, scale="log"), length=1), 1, 1024),
        ],
    )
    def test_log_scaled_donor_outside_bounds_lands_on_the_bound(
        self,
        space: ArraySpace[NumericLeafT, NumericLeafT],
        low: NumericLeafT,
        high: NumericLeafT,
        mutation_factor: float,
    ) -> None:
        upper_donor = _single_leaf_donor(
            space,
            base=high,
            first=high,
            second=low,
            mutation_factor=mutation_factor,
        )
        lower_donor = _single_leaf_donor(
            space,
            base=low,
            first=low,
            second=high,
            mutation_factor=mutation_factor,
        )

        assert upper_donor == pytest.approx(high, rel=1e-12)
        assert lower_donor == pytest.approx(low, rel=1e-12)

    def test_csa_operator_uses_log_coordinates_for_log_scaled_leaves(self) -> None:
        space = ArraySpace(RealSpace(1e-6, 1.0, scale="log"), length=1)
        operator = DifferentialEvolutionVariation(
            space=space,
            mutation_range=(0.5, 0.5),
            recombination_probability=1.0,
            n_cross=1,
        )

        child = operator.apply(
            parents=((1e-1,), (1e-3,), (1e-2,), (1e-4,)),
            random_state=np.random.RandomState(0),
        )

        assert child[0] == pytest.approx(1e-2, rel=1e-12)

    def test_log_scaled_run_matches_linear_run_over_log_coordinates(self) -> None:
        low, high = 1e-6, 1.0
        log_space = ArraySpace(RealSpace(low, high, scale="log"), length=3)
        coordinate_space = ArraySpace(RealSpace(log(low), log(high)), length=3)
        log_objective = RecordingDecadeObjective(to_coordinate=True)
        coordinate_objective = RecordingDecadeObjective(to_coordinate=False)

        for space, objective in (
            (log_space, log_objective),
            (coordinate_space, coordinate_objective),
        ):
            study = Study(
                problem=Problem(space=space, objective=objective),
                run_method=DifferentialEvolutionOptimizer(
                    space=space,
                    population_size=8,
                    random_state=5,
                ),
                evaluator=SequentialEvaluator[
                    Sequence[float],
                    tuple[float, ...],
                ](),
            )
            _ = study.optimize(max_evaluations=160)

        assert len(log_objective.candidates) == 160
        assert len(coordinate_objective.candidates) == 160
        for log_candidate, coordinate_candidate in zip(
            log_objective.candidates,
            coordinate_objective.candidates,
            strict=True,
        ):
            assert log_candidate == pytest.approx(
                tuple(exp(coordinate) for coordinate in coordinate_candidate),
                rel=1e-9,
            )
