"""Tests for built-in CSA variation operators."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from math import inf, nan, nextafter
from sys import float_info
from typing import Literal, TypeVar

import numpy as np
import pytest
from typing_extensions import override

from variopt import (
    ArraySpace,
    DiversityMetric,
    EvaluationRequest,
    IntegerSpace,
    Objective,
    Problem,
    Proposal,
    RealSpace,
    RecordSpace,
    Study,
    VariationOperator,
)
from variopt.algorithms.population.csa import (
    BoundedMutation,
    CSACutoffSchedule,
    CSAOptimizer,
    CSAPerturbationSchedule,
    CSAPerturbationSpec,
    CSAProfile,
    CSAProposalPolicy,
    DifferentialEvolutionVariation,
    MixtureVariation,
    RandomResetMutation,
    UniformCrossover,
)
from variopt.algorithms.population.csa.engine.ask import (
    apply_variation_operator_from_validated_parents,
    emit_structured_mutation_candidate,
)
from variopt.algorithms.population.csa.generation.proposal.logic import (
    mutation_leaf_weights,
    select_weighted_mutation_leaf_paths,
)
from variopt.algorithms.population.csa.generation.proposal.state import (
    CSAProposalState,
    ProposalAttribution,
    ProposalLeafStat,
)
from variopt.algorithms.population.csa.operators.editing import (
    sample_exchange_count,
)
from variopt.algorithms.population.csa.operators.mutation import (
    bounded_mutation_on_paths,
)
from variopt.evaluators import SequentialEvaluator
from variopt.spaces import (
    LeafPath,
    StructuredLeafSpace,
    StructuredSearchSpace,
)
from variopt.spaces.types import SpaceCandidateValue

ConditionalNumericCandidate = tuple[int, int]
RequestCandidateT = TypeVar("RequestCandidateT")


def _requests(
    proposals: tuple[Proposal[RequestCandidateT], ...],
) -> tuple[EvaluationRequest[RequestCandidateT], ...]:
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


@dataclass(frozen=True)
class NoActiveNumericPairSpace(ConditionalNumericPairSpace):
    """Test-only structured space whose valid candidates expose no active leaves."""

    @override
    def active_leaf_paths(
        self,
        candidate: ConditionalNumericCandidate,
    ) -> tuple[LeafPath, ...]:
        self.validate(candidate)
        return ()


class ConditionalNumericPairDistance(DiversityMetric[ConditionalNumericCandidate]):
    """Manhattan distance over test-only conditional numeric pairs."""

    @override
    def distance(
        self,
        left: ConditionalNumericCandidate,
        right: ConditionalNumericCandidate,
    ) -> float:
        return float(abs(left[0] - right[0]) + abs(left[1] - right[1]))


class ConditionalNumericPairObjective(Objective[ConditionalNumericCandidate]):
    """Quadratic objective over test-only conditional numeric pairs."""

    @override
    def evaluate(self, candidate: ConditionalNumericCandidate) -> float:
        return float(candidate[0] * candidate[0] + candidate[1] * candidate[1])


class IntegerAbsoluteDistance(DiversityMetric[int]):
    """Absolute-value diversity for scalar integer candidates."""

    @override
    def distance(self, left: int, right: int) -> float:
        return float(abs(left - right))


class IntegerSquareObjective(Objective[int]):
    """Scalar quadratic objective with a minimum at zero."""

    @override
    def evaluate(self, candidate: int) -> float:
        return float(candidate * candidate)


@dataclass(frozen=True)
class _IndexedOperator(VariationOperator[int]):
    index: int

    @property
    @override
    def arity(self) -> int:
        return 1

    @override
    def apply(self, parents: Sequence[int], random_state: np.random.RandomState) -> int:
        return self.index


def _indexed_mixture(weights: tuple[float, ...]) -> MixtureVariation[int]:
    return MixtureVariation(
        operators=tuple(_IndexedOperator(index) for index in range(len(weights))),
        weights=weights,
    )


# The first two positive cumulative ratios both round down to zero.
_MIXED_SCALE_WEIGHTS = (0.0, 5e-324, 5e-324, float_info.max, 0.0)


class OperatorTests:
    """Unit tests for built-in CSA operator behavior."""

    @pytest.mark.parametrize("value", [nan, -inf, inf, 0.0, nextafter(1.0, inf)])
    def test_fraction_operators_reject_out_of_range_values(self, value: float) -> None:
        space = ArraySpace(RealSpace(-1.0, 1.0), length=2)

        with pytest.raises(ValueError, match="max_exchange_fraction"):
            _ = UniformCrossover(space=space, max_exchange_fraction=value)
        with pytest.raises(ValueError, match="max_exchange_fraction"):
            _ = RandomResetMutation(space=space, max_exchange_fraction=value)
        with pytest.raises(ValueError, match="max_perturbation_fraction"):
            _ = BoundedMutation(space=space, max_perturbation_fraction=value)

    @pytest.mark.parametrize("value", [nextafter(0.0, inf), 1.0])
    def test_fraction_operator_accepts_valid_interval_edges(self, value: float) -> None:
        space = ArraySpace(RealSpace(-1.0, 1.0), length=2)
        operator = UniformCrossover(space=space, max_exchange_fraction=value)

        assert operator.max_exchange_fraction == value

    @pytest.mark.parametrize(
        "value", [nan, -inf, inf, nextafter(0.0, -inf), nextafter(1.0, inf)]
    )
    def test_de_operator_rejects_out_of_range_probability(self, value: float) -> None:
        space = ArraySpace(RealSpace(-1.0, 1.0), length=2)

        with pytest.raises(ValueError, match="recombination_probability"):
            _ = DifferentialEvolutionVariation(
                space=space, recombination_probability=value
            )

    @pytest.mark.parametrize("value", [0.0, 1.0])
    def test_de_operator_accepts_probability_endpoints(self, value: float) -> None:
        space = ArraySpace(RealSpace(-1.0, 1.0), length=2)
        operator = DifferentialEvolutionVariation(
            space=space, recombination_probability=value
        )

        assert operator.recombination_probability == value

    def seed_for_exchange_count(
        self,
        *,
        leaf_count: int,
        max_exchange_fraction: float,
        target: int,
    ) -> int:
        """Return one deterministic seed that samples the requested count."""
        for seed in range(1000):
            if (
                sample_exchange_count(
                    leaf_count=leaf_count,
                    max_exchange_fraction=max_exchange_fraction,
                    random_state=rng(seed),
                )
                == target
            ):
                return seed
        msg = f"no seed sampled exchange count {target}"
        raise AssertionError(msg)

    def test_sample_exchange_count_can_attain_fractional_cap(self) -> None:
        seed = self.seed_for_exchange_count(
            leaf_count=6,
            max_exchange_fraction=0.5,
            target=3,
        )

        exchange_count = sample_exchange_count(
            leaf_count=6,
            max_exchange_fraction=0.5,
            random_state=rng(seed),
        )

        assert exchange_count == 3

    def test_sample_exchange_count_rejects_non_positive_leaf_count(self) -> None:
        with pytest.raises(ValueError, match="leaf_count must be positive"):
            _ = sample_exchange_count(
                leaf_count=0,
                max_exchange_fraction=1.0,
                random_state=rng(0),
            )

    @pytest.mark.parametrize(
        ("leaf_count", "max_exchange_fraction", "expected"),
        (
            (1, 1.0, 1),
            (5, 0.01, 1),
            (9, 0.111, 1),
            (5, 1.0, 5),
            (5, 0.5, 2),
            (6, 0.5, 3),
            (7, 0.5, 3),
        ),
    )
    def test_sample_exchange_count_bounds_are_inclusive(
        self,
        leaf_count: int,
        max_exchange_fraction: float,
        expected: int,
    ) -> None:
        seed = self.seed_for_exchange_count(
            leaf_count=leaf_count,
            max_exchange_fraction=max_exchange_fraction,
            target=expected,
        )

        exchange_count = sample_exchange_count(
            leaf_count=leaf_count,
            max_exchange_fraction=max_exchange_fraction,
            random_state=rng(seed),
        )

        assert exchange_count == expected

    def test_uniform_crossover_full_exchange_stays_valid(self) -> None:
        space = ArraySpace(IntegerSpace(0, 9), length=4)
        operator = UniformCrossover(space=space, max_exchange_fraction=1.0)

        child = operator.apply(
            parents=((1, 2, 3, 4), (5, 6, 7, 8)),
            random_state=rng(5),
        )

        assert len(child) == 4
        assert all(value in {1, 2, 3, 4, 5, 6, 7, 8} for value in child)
        space.validate(child)

    def test_uniform_crossover_copies_partner_coordinates(self) -> None:
        space = ArraySpace(IntegerSpace(0, 9), length=4)
        operator = UniformCrossover(
            space=space,
            max_exchange_fraction=1.0,
        )

        child = operator.apply(
            parents=((1, 1, 1, 1), (9, 9, 9, 9)),
            random_state=rng(0),
        )

        assert len(child) == 4
        assert all(value in {1, 9} for value in child)
        assert child != (1, 1, 1, 1)

    def test_uniform_crossover_validated_parent_fast_path_matches_apply(self) -> None:
        space = ArraySpace(IntegerSpace(0, 9), length=4)
        operator = UniformCrossover(space=space, max_exchange_fraction=1.0)
        parents = ((1, 2, 3, 4), (5, 6, 7, 8))

        public_child = operator.apply(parents=parents, random_state=rng(5))
        fast_child = operator.apply_from_validated_parents(
            parents=parents,
            random_state=rng(5),
        )

        assert fast_child == public_child

    @pytest.mark.parametrize("shared_space", [False, True])
    def test_csa_validated_parent_dispatch_matches_apply(
        self,
        shared_space: bool,
    ) -> None:
        @dataclass(frozen=True)
        class RecordingArraySpace(ArraySpace[int, int]):
            validated: list[tuple[int, ...]] = field(
                default_factory=list,
                init=False,
                compare=False,
            )

            @override
            def validate(self, candidate: tuple[int, ...]) -> None:
                self.validated.append(candidate)
                super().validate(candidate)

        space = RecordingArraySpace(IntegerSpace(0, 9), length=4)
        parent_space = (
            space if shared_space else RecordingArraySpace(IntegerSpace(0, 9), length=4)
        )
        operator = UniformCrossover(space=space, max_exchange_fraction=1.0)
        parents = ((1, 2, 3, 4), (5, 6, 7, 8))
        for parent in parents:
            parent_space.validate(parent)

        public_rng = rng(5)
        public_child = operator.apply(parents=parents, random_state=public_rng)
        space.validated.clear()

        dispatch_rng = rng(5)
        dispatched_child = apply_variation_operator_from_validated_parents(
            operator=operator,
            validated_parent_space=parent_space,
            parents=parents,
            random_state=dispatch_rng,
        )

        assert space == parent_space
        assert dispatched_child == public_child
        assert repr(dispatch_rng.get_state()) == repr(public_rng.get_state())
        assert space.validated == ([] if shared_space else [*parents, public_child])

    def test_csa_validated_parent_dispatch_preserves_subclass_apply_override(
        self,
    ) -> None:
        class CustomCrossover(UniformCrossover[tuple[int, ...], tuple[int, ...]]):
            """Test subclass with custom public operator semantics."""

            @override
            def apply(
                self,
                parents: Sequence[tuple[int, ...]],
                random_state: np.random.RandomState,
            ) -> tuple[int, ...]:
                return tuple(42 for _ in parents[0])

        space = ArraySpace(IntegerSpace(0, 99), length=2)
        operator = CustomCrossover(space=space, max_exchange_fraction=1.0)
        parents = ((1, 2), (3, 4))

        dispatched_child = apply_variation_operator_from_validated_parents(
            operator=operator,
            validated_parent_space=space,
            parents=parents,
            random_state=rng(0),
        )

        assert dispatched_child == (42, 42)

    def test_bounded_mutation_on_paths_does_not_revalidate_per_leaf_read(self) -> None:
        validate_count = 0

        class CountingIntegerSpace(IntegerSpace):
            """Integer space that counts validation calls."""

            @override
            def validate(self, candidate: int) -> None:
                nonlocal validate_count
                validate_count += 1
                super().validate(candidate)

        leaf_space = CountingIntegerSpace(0, 9)
        space = ArraySpace(leaf_space, length=4)
        candidate = space.normalize([1, 2, 3, 4])

        validate_count = 0
        _ = bounded_mutation_on_paths(
            space=space,
            candidate=candidate,
            selected_paths=((0,), (1,), (2,)),
            max_perturbation_fraction=0.2,
            random_state=rng(0),
        )

        assert validate_count == 10

    def test_uniform_crossover_rejects_active_topology_mismatch(self) -> None:
        space = ConditionalNumericPairSpace(
            head_space=IntegerSpace(0, 9),
            tail_space=IntegerSpace(0, 9),
        )
        operator = UniformCrossover(
            space=space,
            max_exchange_fraction=1.0,
        )

        with pytest.raises(ValueError, match="matching active topology"):
            _ = operator.apply(
                parents=((0, 1), (1, 9)),
                random_state=rng(0),
            )

    def test_uniform_crossover_fast_path_rejects_active_topology_mismatch(self) -> None:
        space = ConditionalNumericPairSpace(
            head_space=IntegerSpace(0, 9),
            tail_space=IntegerSpace(0, 9),
        )
        operator = UniformCrossover(space=space, max_exchange_fraction=1.0)

        with pytest.raises(ValueError, match="matching active topology"):
            _ = operator.apply_from_validated_parents(
                parents=((0, 1), (1, 9)),
                random_state=rng(0),
            )

    def test_random_reset_mutation_resamples_within_bounds(self) -> None:
        space = ArraySpace(RealSpace(-1.0, 1.0), length=3)
        operator = RandomResetMutation(
            space=space,
            max_exchange_fraction=1.0,
        )

        child = operator.apply(
            parents=((0.0, 0.0, 0.0),),
            random_state=rng(0),
        )

        assert len(child) == 3
        assert all(-1.0 <= value <= 1.0 for value in child)
        assert child != (0.0, 0.0, 0.0)

    def test_random_reset_validated_parent_fast_path_matches_apply(self) -> None:
        space = ArraySpace(RealSpace(-1.0, 1.0), length=3)
        operator = RandomResetMutation(space=space, max_exchange_fraction=1.0)
        parents = ((0.0, 0.0, 0.0),)

        public_child = operator.apply(parents=parents, random_state=rng(0))
        fast_child = operator.apply_from_validated_parents(
            parents=parents,
            random_state=rng(0),
        )

        assert fast_child == public_child

    def test_random_reset_native_path_selection_preserves_child_and_rng(self) -> None:
        space = ArraySpace(RealSpace(-1.0, 1.0), length=5)
        operator = RandomResetMutation(space=space, max_exchange_fraction=0.8)
        candidate = (0.0, 0.0, 0.0, 0.0, 0.0)
        direct_random_state = rng(17)
        planned_random_state = rng(17)

        direct_child = operator.apply_from_validated_parents(
            parents=(candidate,),
            random_state=direct_random_state,
        )
        selected_paths = operator.select_mutation_leaf_paths(
            space.active_leaf_paths_for_validated_candidate(candidate),
            planned_random_state,
        )
        planned_child = operator.apply_validated_space_candidate_on_paths(
            candidate,
            selected_paths,
            planned_random_state,
        )

        assert planned_child == direct_child
        assert repr(planned_random_state.get_state()) == repr(
            direct_random_state.get_state()
        )

    def test_random_reset_space_candidate_path_editing_validates_candidate(
        self,
    ) -> None:
        space = ArraySpace(IntegerSpace(0, 9), length=2)
        operator = RandomResetMutation(space=space, max_exchange_fraction=1.0)

        with pytest.raises(ValueError, match="outside the declared bounds"):
            _ = operator.apply_space_candidate_on_paths(
                candidate=(999, 999),
                selected_paths=((0,),),
                random_state=rng(0),
            )

    def test_bounded_mutation_stays_inside_declared_bounds(self) -> None:
        space = ArraySpace(RealSpace(-2.0, 2.0), length=3)
        operator = BoundedMutation(
            space=space,
            max_perturbation_fraction=0.25,
        )

        child = operator.apply(
            parents=((1.5, -1.5, 0.5),),
            random_state=rng(1),
        )

        assert len(child) == 3
        assert all(-2.0 <= value <= 2.0 for value in child)

    def test_bounded_mutation_validated_parent_fast_path_matches_apply(self) -> None:
        space = ArraySpace(RealSpace(-2.0, 2.0), length=3)
        operator = BoundedMutation(space=space, max_perturbation_fraction=0.25)
        parents = ((1.5, -1.5, 0.5),)

        public_child = operator.apply(parents=parents, random_state=rng(1))
        fast_child = operator.apply_from_validated_parents(
            parents=parents,
            random_state=rng(1),
        )

        assert fast_child == public_child

    def test_bounded_native_path_selection_preserves_child_and_rng(self) -> None:
        space = ArraySpace(RealSpace(-2.0, 2.0), length=5)
        operator = BoundedMutation(space=space, max_perturbation_fraction=0.8)
        candidate = (1.5, -1.5, 0.5, -0.5, 0.0)
        direct_random_state = rng(19)
        planned_random_state = rng(19)

        direct_child = operator.apply_from_validated_parents(
            parents=(candidate,),
            random_state=direct_random_state,
        )
        selected_paths = operator.select_mutation_leaf_paths(
            space.active_leaf_paths_for_validated_candidate(candidate),
            planned_random_state,
        )
        planned_child = operator.apply_validated_space_candidate_on_paths(
            candidate,
            selected_paths,
            planned_random_state,
        )

        assert planned_child == direct_child
        assert repr(planned_random_state.get_state()) == repr(
            direct_random_state.get_state()
        )

    @pytest.mark.parametrize("evidence_kind", ["none", "partial", "uniform"])
    def test_adaptive_bounded_mutation_preserves_native_sampling_until_biased(
        self,
        evidence_kind: Literal["none", "partial", "uniform"],
    ) -> None:
        space = ArraySpace(RealSpace(-2.0, 2.0), length=4)
        operator = BoundedMutation(space=space, max_perturbation_fraction=0.75)
        candidate = (1.5, -1.5, 0.5, -0.5)
        leaf_stats: tuple[ProposalLeafStat, ...] = ()
        if evidence_kind == "partial":
            leaf_stats = (
                ProposalLeafStat(
                    path=(0,),
                    observation_count=1,
                    discounted_observation_weight=1.0,
                ),
            )
        elif evidence_kind == "uniform":
            leaf_stats = tuple(
                ProposalLeafStat(
                    path=(index,),
                    observation_count=1,
                    discounted_observation_weight=1.0,
                )
                for index in range(4)
            )
        proposal_state = CSAProposalState(
            policy=CSAProposalPolicy(enabled=True),
            leaf_stats=leaf_stats,
        )
        seeds = range(42) if evidence_kind == "none" else (23,)
        for seed in seeds:
            native_random_state = rng(seed)
            adaptive_random_state = rng(seed)

            native_child = operator.apply_from_validated_parents(
                parents=(candidate,),
                random_state=native_random_state,
            )
            adaptive_child = emit_structured_mutation_candidate(
                operator=operator,
                proposal_state=proposal_state,
                seed_candidate=candidate,
                mutation_family_index=0,
                random_state=adaptive_random_state,
            )

            assert adaptive_child.candidate == native_child
            assert repr(adaptive_random_state.get_state()) == repr(
                native_random_state.get_state()
            )

    def test_adaptive_record_reset_preserves_native_sampling_without_evidence(
        self,
    ) -> None:
        space = RecordSpace(
            temperature=RealSpace(-1.0, 1.0),
            depth=IntegerSpace(0, 9),
            width=RealSpace(0.0, 2.0),
        )
        operator = RandomResetMutation(space=space, max_exchange_fraction=0.75)
        candidate = space.normalize({"temperature": 0.0, "depth": 3, "width": 1.0})
        proposal_state = CSAProposalState.from_policy(CSAProposalPolicy(enabled=True))
        for seed in range(42):
            native_random_state = rng(seed)
            adaptive_random_state = rng(seed)

            native_child = operator.apply_from_validated_parents(
                parents=(candidate,),
                random_state=native_random_state,
            )
            adaptive_child = emit_structured_mutation_candidate(
                operator=operator,
                proposal_state=proposal_state,
                seed_candidate=candidate,
                mutation_family_index=0,
                random_state=adaptive_random_state,
            )

            assert adaptive_child.candidate == native_child
            assert repr(adaptive_random_state.get_state()) == repr(
                native_random_state.get_state()
            )

    def test_adaptive_single_leaf_reset_preserves_native_sampling_and_rng(self) -> None:
        space = ArraySpace(IntegerSpace(0, 9), length=1)
        operator = RandomResetMutation(space=space, max_exchange_fraction=1.0)
        candidate = (3,)
        proposal_state = CSAProposalState.from_policy(CSAProposalPolicy(enabled=True))
        native_random_state = rng(41)
        adaptive_random_state = rng(41)

        native_child = operator.apply_from_validated_parents(
            parents=(candidate,),
            random_state=native_random_state,
        )
        adaptive_child = emit_structured_mutation_candidate(
            operator=operator,
            proposal_state=proposal_state,
            seed_candidate=candidate,
            mutation_family_index=0,
            random_state=adaptive_random_state,
        )

        assert adaptive_child.candidate == native_child
        assert repr(adaptive_random_state.get_state()) == repr(
            native_random_state.get_state()
        )

    def test_complete_biased_leaf_evidence_activates_weighted_sampling(self) -> None:
        space = ArraySpace(RealSpace(-2.0, 2.0), length=4)
        operator = BoundedMutation(space=space, max_perturbation_fraction=0.75)
        candidate = (1.5, -1.5, 0.5, -0.5)
        proposal_state = CSAProposalState(
            policy=CSAProposalPolicy(enabled=True, leaf_bias_strength=10.0),
            leaf_stats=tuple(
                ProposalLeafStat(
                    path=(index,),
                    observation_count=1,
                    discounted_survival_efficiency=(1.0 if index == 0 else 0.0),
                    discounted_observation_weight=1.0,
                )
                for index in range(4)
            ),
        )
        expected_random_state = rng(31)
        adaptive_random_state = rng(31)
        editable_paths = space.active_leaf_paths_for_validated_candidate(candidate)
        exchange_count = sample_exchange_count(
            leaf_count=len(editable_paths),
            max_exchange_fraction=operator.max_selected_path_fraction,
            random_state=expected_random_state,
        )
        weights = mutation_leaf_weights(
            state=proposal_state,
            leaf_paths=editable_paths,
        )
        expected_paths = select_weighted_mutation_leaf_paths(
            leaf_paths=editable_paths,
            weights=weights,
            exchange_count=exchange_count,
            random_state=expected_random_state,
        )
        expected_candidate = operator.apply_validated_space_candidate_on_paths(
            candidate,
            expected_paths,
            expected_random_state,
        )

        adaptive_child = emit_structured_mutation_candidate(
            operator=operator,
            proposal_state=proposal_state,
            seed_candidate=candidate,
            mutation_family_index=0,
            random_state=adaptive_random_state,
        )

        assert adaptive_child.candidate == expected_candidate
        assert repr(adaptive_random_state.get_state()) == repr(
            expected_random_state.get_state()
        )

    def test_bounded_space_candidate_path_editing_validates_candidate(self) -> None:
        space = ArraySpace(IntegerSpace(0, 9), length=2)
        operator = BoundedMutation(space=space, max_perturbation_fraction=0.1)

        with pytest.raises(ValueError, match="outside the declared bounds"):
            _ = operator.apply_space_candidate_on_paths(
                candidate=(1, 999),
                selected_paths=((0,),),
                random_state=rng(0),
            )

    def test_differential_evolution_variation_matches_expected_numeric_donor(
        self,
    ) -> None:
        space = ArraySpace(RealSpace(-10.0, 10.0), length=2)
        operator = DifferentialEvolutionVariation(
            space=space,
            mutation_range=(0.5, 0.5),
            recombination_probability=1.0,
            n_cross=1,
        )

        child = operator.apply(
            parents=(
                (0.0, 0.0),
                (1.0, 2.0),
                (4.0, 8.0),
                (2.0, 1.0),
            ),
            random_state=rng(0),
        )

        assert child == (2.0, 5.5)

    def test_differential_evolution_variation_rejects_active_topology_mismatch(
        self,
    ) -> None:
        space = ConditionalNumericPairSpace(
            head_space=IntegerSpace(0, 9),
            tail_space=IntegerSpace(0, 9),
        )
        operator = DifferentialEvolutionVariation(
            space=space,
            mutation_range=(0.5, 0.5),
            recombination_probability=1.0,
            n_cross=1,
        )

        with pytest.raises(ValueError, match="matching active topology"):
            _ = operator.apply(
                parents=(
                    (0, 1),
                    (1, 1),
                    (1, 4),
                    (1, 2),
                ),
                random_state=rng(0),
            )

    @pytest.mark.parametrize("weight", [nan, inf])
    def test_mixture_rejects_nonfinite_weights_at_construction(
        self,
        weight: float,
    ) -> None:
        space = IntegerSpace(0, 9)

        with pytest.raises(ValueError, match="weights must be finite"):
            _ = MixtureVariation(
                operators=(
                    RandomResetMutation(space=space),
                    BoundedMutation(space=space),
                ),
                weights=(weight, 0.0),
            )

    def test_mixture_variation_supports_mixed_arities(self) -> None:
        space = IntegerSpace(0, 9)
        operator = MixtureVariation(
            operators=(
                RandomResetMutation(space=space, max_exchange_fraction=1.0),
                UniformCrossover(space=space, max_exchange_fraction=1.0),
            ),
            weights=(0.0, 1.0),
        )

        child = operator.apply(
            parents=(3, 9),
            random_state=rng(0),
        )

        assert operator.arity == 2
        assert child == 9

    @pytest.mark.parametrize(
        "weights",
        [
            pytest.param((0.0, 1.0, 0.0), id="zero-weights"),
            pytest.param(_MIXED_SCALE_WEIGHTS, id="coincident-cutoffs"),
        ],
    )
    def test_mixture_selects_first_positive_weight_at_zero_draw(
        self,
        weights: tuple[float, ...],
    ) -> None:
        operator = _indexed_mixture(weights)
        random_state = rng(7)
        state = random_state.get_state()
        assert isinstance(state, tuple)
        algorithm, keys, *_ = state
        keys[:2] = 0
        zero_draw_state = (algorithm, keys, 0, 0, 0.0)
        random_state.set_state(zero_draw_state)
        assert random_state.random_sample() == 0.0
        random_state.set_state(zero_draw_state)

        assert operator.apply(parents=(0,), random_state=random_state) == 1

    @pytest.mark.parametrize(
        ("weights", "seed", "expected"),
        [
            pytest.param((1e308, 1e308), 5, 0, id="overflowing-total"),
            pytest.param((5e-324, 5e-324), 0, 1, id="subnormal-threshold"),
            pytest.param((5e-324, 0.0), 0, 0, id="trailing-zero-at-rounded-total"),
            pytest.param(_MIXED_SCALE_WEIGHTS, 0, 3, id="mixed-scales"),
        ],
    )
    def test_mixture_samples_extreme_finite_weights_with_one_draw(
        self,
        weights: tuple[float, ...],
        seed: int,
        expected: int,
    ) -> None:
        operator = _indexed_mixture(weights)
        random_state = rng(seed)
        reference = rng(seed)
        _ = reference.random_sample()

        assert operator.apply(parents=(0,), random_state=random_state) == expected
        assert random_state.random_sample() == reference.random_sample()

    @pytest.mark.parametrize(
        ("shift_tail", "expected"),
        [(False, 0), (True, 2)],
        ids=["exact-boundary", "boundary-rounded-up-to-draw"],
    )
    def test_mixture_compares_against_exact_closed_upper_bound(
        self,
        shift_tail: bool,
        expected: int,
    ) -> None:
        draw = rng(0).random_sample()
        tail = 1.0 - draw
        if shift_tail:
            tail = nextafter(tail, inf)
        operator = _indexed_mixture((draw, 0.0, tail))

        assert operator.apply(parents=(0,), random_state=rng(0)) == expected

    def test_replacing_mixture_weights_updates_selection(self) -> None:
        original = _indexed_mixture((1.0, 3.0))
        updated = replace(original, weights=(3.0, 1.0))

        assert original.weights == (1.0, 3.0)
        assert updated.weights == (3.0, 1.0)
        assert original.apply(parents=(0,), random_state=rng(0)) == 1
        assert updated.apply(parents=(0,), random_state=rng(0)) == 0

    @pytest.mark.parametrize("weight", [nan, inf])
    def test_replacing_mixture_weights_rejects_nonfinite_inputs(
        self,
        weight: float,
    ) -> None:
        original = _indexed_mixture((1.0, 1.0))

        with pytest.raises(ValueError, match="weights must be finite"):
            _ = replace(original, weights=(weight, 1.0))

    def test_builtin_mutations_preserve_candidate_when_active_topology_is_empty(
        self,
    ) -> None:
        space = NoActiveNumericPairSpace(
            head_space=IntegerSpace(0, 0),
            tail_space=IntegerSpace(0, 0),
        )
        candidate = (0, 0)
        reset_operator = RandomResetMutation(space=space)
        bounded_operator = BoundedMutation(space=space)

        assert (
            reset_operator.apply(
                parents=(candidate,),
                random_state=rng(0),
            )
            == candidate
        )
        assert (
            reset_operator.apply_from_validated_parents(
                parents=(candidate,),
                random_state=rng(0),
            )
            == candidate
        )
        assert (
            bounded_operator.apply(
                parents=(candidate,),
                random_state=rng(0),
            )
            == candidate
        )
        assert (
            bounded_operator.apply_from_validated_parents(
                parents=(candidate,),
                random_state=rng(0),
            )
            == candidate
        )

    @pytest.mark.parametrize("mutation_kind", ["bounded", "reset"])
    @pytest.mark.parametrize("proposal_policy_enabled", [False, True])
    def test_csa_ask_preserves_seed_when_active_topology_is_empty(
        self,
        proposal_policy_enabled: bool,
        mutation_kind: Literal["bounded", "reset"],
    ) -> None:
        space = NoActiveNumericPairSpace(
            head_space=IntegerSpace(0, 0),
            tail_space=IntegerSpace(0, 0),
        )
        mutation_operator = (
            BoundedMutation(space=space)
            if mutation_kind == "bounded"
            else RandomResetMutation(space=space)
        )
        optimizer = CSAOptimizer(
            space=space,
            diversity_metric=ConditionalNumericPairDistance(),
            bank_capacity=2,
            profile=CSAProfile(
                perturbation_schedule=CSAPerturbationSchedule(
                    mutation_family=(CSAPerturbationSpec(mutation_operator),),
                    shuffle_children=False,
                ),
                proposal_policy=CSAProposalPolicy(enabled=proposal_policy_enabled),
                seed_count=1,
                cutoff_schedule=CSACutoffSchedule(
                    initial_distance_cutoff=1.0,
                    minimum_distance_cutoff=1.0,
                ),
            ),
            random_state=0,
        )
        problem = Problem(space=space, objective=ConditionalNumericPairObjective())
        evaluator = SequentialEvaluator[
            ConditionalNumericCandidate,
            ConditionalNumericCandidate,
        ]()
        state = optimizer.create_initial_state()

        initial_proposals, state = optimizer.ask(state, batch_size=2)
        initial_outcomes = evaluator.evaluate(
            problem,
            _requests(initial_proposals),
        )
        state = optimizer.tell(
            state,
            tuple(outcome.observation for outcome in initial_outcomes),
        )
        proposals, state = optimizer.ask(state, batch_size=1)
        proposal_id = proposals[0].proposal_id
        assert proposal_id is not None
        attribution = state.proposal_state.get_pending_attribution(proposal_id)

        assert tuple(proposal.candidate for proposal in proposals) == ((0, 0),)
        if proposal_policy_enabled:
            assert type(attribution) is ProposalAttribution
            assert attribution.mutated_leaf_paths == ()
            assert attribution.generator_kind == "passthrough"
        else:
            assert attribution is None


class OptimizationSmokeTests:
    """Smoke tests showing the built-in operators can reduce objective values."""

    def test_built_in_csa_variation_can_minimize_scalar_quadratic(self) -> None:
        problem, variation = build_scalar_quadratic_setup()

        initial_optimizer = CSAOptimizer(
            space=problem.space,
            diversity_metric=IntegerAbsoluteDistance(),
            bank_capacity=8,
            profile=CSAProfile(
                perturbation_schedule=CSAPerturbationSchedule(
                    mutation_family=(CSAPerturbationSpec(variation),),
                ),
                seed_count=3,
                cutoff_schedule=CSACutoffSchedule(
                    reduction_factor=0.8,
                    stagnation_update_limit=0,
                ),
            ),
            random_state=1,
        )
        evaluator = SequentialEvaluator[int, int]()
        initial_state = initial_optimizer.create_initial_state()
        initial_proposals, _ = initial_optimizer.ask(initial_state, batch_size=8)
        initial_outcomes = evaluator.evaluate(
            problem,
            _requests(initial_proposals),
        )
        initial_best_value = min(
            outcome.observation.value for outcome in initial_outcomes
        )

        optimizer = CSAOptimizer(
            space=problem.space,
            diversity_metric=IntegerAbsoluteDistance(),
            bank_capacity=8,
            profile=CSAProfile(
                perturbation_schedule=CSAPerturbationSchedule(
                    mutation_family=(CSAPerturbationSpec(variation),),
                ),
                seed_count=3,
                cutoff_schedule=CSACutoffSchedule(
                    reduction_factor=0.8,
                    stagnation_update_limit=0,
                ),
            ),
            random_state=1,
        )
        study = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=SequentialEvaluator[int, int](),
        )

        result, _ = study.optimize(max_evaluations=40)

        assert result.best_observation is not None
        assert result.best_observation is not None
        assert result.best_observation.value < initial_best_value


def rng(seed: int) -> np.random.RandomState:
    return np.random.RandomState(seed)


def build_scalar_quadratic_setup() -> tuple[Problem[int, int], MixtureVariation[int]]:
    problem = Problem(
        space=IntegerSpace(-10, 10),
        objective=IntegerSquareObjective(),
    )
    variation = MixtureVariation(
        operators=(
            RandomResetMutation(
                space=problem.space,
                max_exchange_fraction=1.0,
            ),
            BoundedMutation(
                space=problem.space,
                max_perturbation_fraction=0.5,
            ),
        ),
        weights=(2.0, 1.0),
    )
    return problem, variation
