"""Tests for space-derived CSA default components."""

import json
from collections.abc import Sequence
from dataclasses import replace
from typing import Literal, TypeVar

import numpy as np
import pytest
from typing_extensions import override

from variopt import (
    ArraySpace,
    CategoricalSpace,
    IntegerSpace,
    Objective,
    PermutationSpace,
    Problem,
    Proposal,
    RealSpace,
    RecordSpace,
    Study,
    TupleSpace,
)
from variopt.algorithms.population.csa import (
    BoundedMutation,
    CSAOptimizer,
    CSAPerturbationSchedule,
    CSAPerturbationSpec,
    CSAProfile,
    CSAProposalPolicy,
    UniformCrossover,
    derive_csa_defaults,
)
from variopt.algorithms.population.csa.engine.ask import (
    apply_variation_operator_from_validated_parents,
)
from variopt.algorithms.population.csa.generation.proposal.logic import (
    mutation_family_key,
    record_proposal_attribution,
    sample_mutation_family_indices,
)
from variopt.algorithms.population.csa.generation.proposal.state import (
    CSAProposalState,
    ProposalAttribution,
)
from variopt.algorithms.population.csa.generation.proposal.state.generation_evidence import (
    ProposalGenerationAdaptationEvidence,
    ProposalLeafAdaptationSummary,
)
from variopt.algorithms.population.permutation import (
    InversionMutation,
    OrderCrossover,
    SwapMutation,
)
from variopt.diversity import (
    DiversityMetric,
    StructuredSpaceDiversityMetric,
)
from variopt.evaluators import SequentialEvaluator
from variopt.operators import VariationOperator
from variopt.sampling import CandidateSampler, SearchSpaceSampler
from variopt.spaces import StructuredSearchSpace
from variopt.spaces.projections import compile_homogeneous_numeric_subspace
from variopt.spaces.types import SpaceBoundaryValue, SpaceCandidateValue

BoundaryT = TypeVar("BoundaryT")
CandidateT = TypeVar("CandidateT", bound=SpaceCandidateValue)
WeightedOrderCandidate = tuple[SpaceCandidateValue, ...]


class IntegerSquareObjective(Objective[int]):
    """Scalar quadratic objective with a minimum at zero."""

    @override
    def evaluate(self, candidate: int) -> float:
        return float(candidate * candidate)


class PermutationMismatchObjective(Objective[tuple[int, ...]]):
    """Objective that counts positional mismatches against the identity permutation."""

    @override
    def evaluate(self, candidate: tuple[int, ...]) -> float:
        mismatch_count = 0
        for index, value in enumerate(candidate):
            if index != value:
                mismatch_count += 1
        return float(mismatch_count)


class WeightedOrderObjective(Objective[WeightedOrderCandidate]):
    """Cost of a weight stored beside a nested permutation."""

    @override
    def evaluate(self, candidate: WeightedOrderCandidate) -> float:
        weight, order = candidate
        assert isinstance(weight, float)
        assert isinstance(order, tuple)

        mismatch_count = sum(1 for index, value in enumerate(order) if index != value)
        return weight + float(mismatch_count)


class CSADefaultComponentTests:
    """Regression tests for CSA default derivation from space semantics."""

    def test_derive_csa_defaults_returns_metric_and_schedule(self) -> None:
        defaults = derive_csa_defaults(IntegerSpace(-10, 10))

        assert isinstance(defaults.sampler, SearchSpaceSampler)
        assert isinstance(defaults.diversity_metric, StructuredSpaceDiversityMetric)
        assert isinstance(defaults.perturbation_schedule, CSAPerturbationSchedule)
        assert len(defaults.perturbation_schedule.regular_family) == 1
        assert len(defaults.perturbation_schedule.initial_family) == 1
        assert len(defaults.perturbation_schedule.mutation_family) == 2
        assert defaults.perturbation_schedule.regular_family[0].count == 2
        assert defaults.perturbation_schedule.initial_family[0].count == 2
        assert defaults.perturbation_schedule.mutation_family[0].count == 2
        assert defaults.perturbation_schedule.mutation_family[1].count == 1

    def test_derive_csa_defaults_supports_joung_2018_style(self) -> None:
        defaults = derive_csa_defaults(
            IntegerSpace(-10, 10),
            style="joung_2018",
        )

        assert len(defaults.perturbation_schedule.regular_family) == 1
        assert len(defaults.perturbation_schedule.initial_family) == 1
        assert len(defaults.perturbation_schedule.mutation_family) == 1
        assert defaults.perturbation_schedule.regular_family[0].count == 10
        assert defaults.perturbation_schedule.initial_family[0].count == 10
        assert defaults.perturbation_schedule.mutation_family[0].count == 10

        regular_operator = defaults.perturbation_schedule.regular_family[0].operator
        initial_operator = defaults.perturbation_schedule.initial_family[0].operator
        mutation_operator = defaults.perturbation_schedule.mutation_family[0].operator

        assert isinstance(regular_operator, UniformCrossover)
        assert regular_operator.max_exchange_fraction == 0.5
        assert isinstance(initial_operator, UniformCrossover)
        assert initial_operator.max_exchange_fraction == 0.2
        assert isinstance(mutation_operator, BoundedMutation)
        assert mutation_operator.max_perturbation_fraction == 0.2

    def test_derive_csa_defaults_uses_permutation_safe_schedule(self) -> None:
        defaults = derive_csa_defaults(PermutationSpace(size=6))

        regular_operator = defaults.perturbation_schedule.regular_family[0].operator
        initial_operator = defaults.perturbation_schedule.initial_family[0].operator
        first_mutation_operator = defaults.perturbation_schedule.mutation_family[
            0
        ].operator
        second_mutation_operator = defaults.perturbation_schedule.mutation_family[
            1
        ].operator

        assert isinstance(regular_operator, OrderCrossover)
        assert isinstance(initial_operator, OrderCrossover)
        assert isinstance(first_mutation_operator, InversionMutation)
        assert isinstance(second_mutation_operator, SwapMutation)

    def test_derived_defaults_can_drive_csa_optimization(self) -> None:
        space = IntegerSpace(-10, 10)
        problem = Problem(
            space=space,
            objective=IntegerSquareObjective(),
        )
        optimizer = CSAOptimizer.from_space_defaults(
            space=space,
            bank_capacity=8,
            profile=CSAProfile(seed_count=3),
            random_state=1,
        )
        study = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=SequentialEvaluator[int, int](),
        )

        result, _ = study.optimize(max_evaluations=40)

        assert result.best_observation is not None

    def test_from_space_defaults_uses_derived_components(self) -> None:
        space = IntegerSpace(-10, 10)
        defaults = derive_csa_defaults(space)

        optimizer = CSAOptimizer.from_space_defaults(
            space=space,
            bank_capacity=4,
            random_state=0,
        )

        assert isinstance(optimizer.sampler, SearchSpaceSampler)
        assert isinstance(optimizer.diversity_metric, StructuredSpaceDiversityMetric)
        assert (
            optimizer.resolved_profile.perturbation_schedule
            == defaults.perturbation_schedule
        )
        assert (
            optimizer.create_initial_state().proposal_state.policy
            == CSAProposalPolicy()
        )
        assert optimizer.resolved_profile.max_bank_capacity == 24
        assert (
            optimizer.resolved_profile.update_policy.far_update_mode == "crowding_aware"
        )

    def test_from_space_defaults_infers_joung_2018_default_schedule_from_profile(
        self,
    ) -> None:
        space = IntegerSpace(-10, 10)
        defaults = derive_csa_defaults(
            space,
            style="joung_2018",
        )

        optimizer = CSAOptimizer.from_space_defaults(
            space=space,
            bank_capacity=4,
            profile=CSAProfile(preset="joung_2018"),
            random_state=0,
        )

        assert optimizer.resolved_profile.seed_count == 6
        assert (
            optimizer.resolved_profile.perturbation_schedule
            == defaults.perturbation_schedule
        )

    def test_from_space_defaults_respects_explicit_overrides(self) -> None:
        space = IntegerSpace(-10, 10)
        custom_sampler = ConstantIntegerSampler(3)
        custom_metric = AbsoluteDistance()
        custom_schedule = CSAPerturbationSchedule(
            mutation_family=(CSAPerturbationSpec(IdentityMutation()),),
        )

        optimizer = CSAOptimizer.from_space_defaults(
            space=space,
            bank_capacity=4,
            profile=CSAProfile(
                preset="joung_2018",
                proposal_policy=CSAProposalPolicy(enabled=True),
            ),
            sampler=custom_sampler,
            diversity_metric=custom_metric,
            perturbation_schedule=custom_schedule,
            random_state=0,
        )

        assert optimizer.sampler is custom_sampler
        assert optimizer.diversity_metric is custom_metric
        assert optimizer.resolved_profile.perturbation_schedule is custom_schedule
        assert optimizer.create_initial_state().proposal_state.policy.enabled
        assert optimizer.resolved_profile.seed_count == 6

    def test_csa_optimizer_can_override_boundary_sampler(self) -> None:
        space = IntegerSpace(-10, 10)
        defaults = derive_csa_defaults(space)
        optimizer = CSAOptimizer(
            space=space,
            diversity_metric=defaults.diversity_metric,
            bank_capacity=4,
            profile=CSAProfile(
                perturbation_schedule=defaults.perturbation_schedule,
                seed_count=2,
            ),
            sampler=ConstantIntegerSampler(7),
            random_state=0,
        )

        proposals, _ = optimizer.ask(optimizer.create_initial_state(), batch_size=1)

        assert len(proposals) == 1
        assert proposals[0].candidate == 7

    def test_from_space_defaults_can_optimize_permutation_space(self) -> None:
        space = PermutationSpace(size=6)
        problem = Problem(
            space=space,
            objective=PermutationMismatchObjective(),
        )
        optimizer = CSAOptimizer.from_space_defaults(
            space=space,
            bank_capacity=8,
            profile=CSAProfile(seed_count=3),
            random_state=0,
        )
        study = Study(
            problem=problem,
            run_method=optimizer,
            evaluator=SequentialEvaluator[Sequence[int], tuple[int, ...]](),
        )

        result, _ = study.optimize(max_evaluations=40)

        assert result.best_observation is not None

    @pytest.mark.parametrize("style", ["variopt", "joung_2018"])
    @pytest.mark.parametrize(
        "space",
        [
            TupleSpace(RealSpace(0.0, 1.0), PermutationSpace(5)),
            RecordSpace(order=PermutationSpace(3), depth=IntegerSpace(0, 4)),
            ArraySpace(PermutationSpace(4), length=2),
        ],
    )
    def test_from_space_defaults_runs_nested_permutations(
        self,
        space: StructuredSearchSpace[BoundaryT, CandidateT],
        style: Literal["variopt", "joung_2018"],
    ) -> None:
        optimizer = CSAOptimizer.from_space_defaults(
            space=space,
            bank_capacity=6,
            profile=CSAProfile(preset=style, seed_count=1),
            random_state=0,
        )
        study = Study(
            problem=Problem(space=space, objective=lambda candidate: 0.0),
            run_method=optimizer,
            evaluator=SequentialEvaluator[BoundaryT, CandidateT](),
        )

        result, _ = study.optimize(max_evaluations=70)

        assert len(result.observations) == 70
        for observation in result.observations:
            space.validate(observation.candidate)

    @pytest.mark.parametrize("style", ["variopt", "joung_2018"])
    def test_wrapping_a_permutation_preserves_schedule_and_random_stream(
        self,
        style: Literal["variopt", "joung_2018"],
    ) -> None:
        order = PermutationSpace(7)
        plain = derive_csa_defaults(order, style=style).perturbation_schedule
        nested = derive_csa_defaults(
            TupleSpace(order), style=style
        ).perturbation_schedule
        plain_rng = np.random.RandomState(7)
        nested_rng = np.random.RandomState(7)
        parents = (tuple(range(7)), tuple(reversed(range(7))))

        for plain_family, nested_family in (
            (plain.regular_family, nested.regular_family),
            (plain.initial_family, nested.initial_family),
            (plain.mutation_family, nested.mutation_family),
        ):
            for original, wrapped in zip(plain_family, nested_family, strict=True):
                assert wrapped.count == original.count
                assert wrapped.operator.arity == original.operator.arity
                inputs = parents[: original.operator.arity]
                for _ in range(10):
                    expected = original.operator.apply(inputs, plain_rng)
                    actual = wrapped.operator.apply(
                        tuple((p,) for p in inputs), nested_rng
                    )
                    assert actual == (expected,)

        assert plain_rng.random_sample() == nested_rng.random_sample()

    def test_mixed_crossovers_count_a_whole_ordering_as_one_unit(self) -> None:
        space = TupleSpace(PermutationSpace(6), *(IntegerSpace(0, 2) for _ in range(9)))
        primary = (tuple(range(6)),) + (0,) * 9
        partner = (tuple(reversed(range(6))),) + (2,) * 9
        schedule = derive_csa_defaults(space, style="joung_2018").perturbation_schedule

        # The ten units allow five edits in regular children and two in initial ones.
        for family, limit in (
            (schedule.regular_family, 5),
            (schedule.initial_family, 2),
        ):
            rng = np.random.RandomState(23)
            mixed_edits = False
            counts = set[int]()
            for _ in range(64):
                child = family[0].operator.apply((primary, partner), rng)
                space.validate(child)
                order, *scalars = child
                assert isinstance(order, tuple)
                assert all(value in (0, 2) for value in scalars)

                # Reversed parents share no positions. Order crossover retains
                # a segment from the primary rather than copying the partner.
                assert any(index == value for index, value in enumerate(order))
                copied = scalars.count(2)
                changed_order = order != primary[0]
                counts.add(copied + int(changed_order))
                if changed_order and copied:
                    mixed_edits = True

            assert mixed_edits
            assert min(counts) == 1
            assert max(counts) == limit

    def test_nested_permutation_mutation_targets_one_array_element_at_a_time(
        self,
    ) -> None:
        space = ArraySpace(PermutationSpace(5), length=2)
        parent = space.normalize(((0, 1, 2, 3, 4), (4, 3, 2, 1, 0)))
        family = derive_csa_defaults(space).perturbation_schedule.mutation_family
        rng = np.random.RandomState(11)

        for spec in family:
            edited = set[int]()
            for _ in range(20):
                child = spec.operator.apply((parent,), rng)
                space.validate(child)
                (index,) = (i for i in range(2) if parent[i] != child[i])
                edited.add(index)

            assert edited == {0, 1}

    def test_bounded_mutation_counts_blocks_and_scalars_in_the_same_edit(self) -> None:
        space = ArraySpace(
            RecordSpace(order=PermutationSpace(5), mode=CategoricalSpace(("a", "b"))),
            length=5,
        )
        rng = np.random.RandomState(23)
        parent = space.sample(rng)
        schedule = derive_csa_defaults(space).perturbation_schedule
        bounded = schedule.mutation_family[0].operator

        # Both inversion and a two-choice categorical mutation always change
        # their target. The 20% cap applies to ten units, not thirty positions.
        edits: set[tuple[str, ...]] = set()
        for _ in range(40):
            child = bounded.apply((parent,), rng)
            space.validate(child)
            changed = [
                key
                for before, after in zip(parent, child, strict=True)
                for key in before
                if before[key] != after[key]
            ]
            assert 1 <= len(changed) <= 2
            edits.add(tuple(sorted(changed)))

        assert ("mode", "order") in edits

    @pytest.mark.parametrize(
        "coupled", [False, True], ids=["independent", "permutation"]
    )
    def test_grouped_mutations_skip_path_and_covariance_attribution(
        self, coupled: bool
    ) -> None:
        positions = (
            PermutationSpace(5)
            if coupled
            else TupleSpace(*(IntegerSpace(0, 4) for _ in range(5)))
        )
        space = TupleSpace(IntegerSpace(0, 10), positions)
        assert compile_homogeneous_numeric_subspace(space) is not None

        optimizer = CSAOptimizer.from_space_defaults(
            space=space,
            bank_capacity=6,
            profile=CSAProfile(
                seed_count=1,
                proposal_policy=CSAProposalPolicy(
                    enabled=True, numeric_covariance_strength=1.0
                ),
            ),
            random_state=19,
        )
        study = Study(
            problem=Problem(space=space, objective=lambda candidate: 0.0),
            run_method=optimizer,
            evaluator=SequentialEvaluator(),
        )
        _, start = study.run(max_evaluations=6)
        _, issued = optimizer.ask(start, batch_size=7)

        # Inspect the first generation before bank survival filters the evidence.
        mutations = [
            item
            for item in issued.proposal_state.pending_attributions
            if isinstance(item, ProposalAttribution)
        ]
        assert len(mutations) == 3
        assert {item.proposal_family_key for item in mutations} == {
            mutation_family_key(0),
            mutation_family_key(1),
        }
        for item in mutations:
            assert bool(item.mutated_leaf_paths) == (not coupled)
            expect_covariance = (
                not coupled and item.proposal_family_key == mutation_family_key(0)
            )
            assert (item.numeric_subspace_attribution is not None) == expect_covariance

    def test_adaptive_nested_permutation_checkpoint_matches_continuation(self) -> None:
        space = TupleSpace(RealSpace(0.0, 1.0), PermutationSpace(5))
        optimizer = CSAOptimizer.from_space_defaults(
            space=space,
            bank_capacity=6,
            profile=CSAProfile(
                seed_count=1,
                proposal_policy=CSAProposalPolicy(
                    enabled=True, numeric_covariance_strength=1.0
                ),
            ),
            random_state=19,
        )
        study = Study(
            problem=Problem(space=space, objective=WeightedOrderObjective()),
            run_method=optimizer,
            evaluator=SequentialEvaluator[
                Sequence[SpaceBoundaryValue], WeightedOrderCandidate
            ](),
        )
        _, start = study.run(max_evaluations=6)
        _, state = study.run(
            max_evaluations=32, initial_state=start, stop_at_checkpoint_boundary=True
        )
        assert state.proposal_state.update_index > 0
        assert len(state.proposal_state.family_stats) == 2
        assert not state.proposal_state.leaf_stats
        assert not state.proposal_state.numeric_covariance_stats

        payload = json.loads(
            json.dumps(optimizer.state_to_dict(state), allow_nan=False)
        )
        restored = optimizer.state_from_dict(payload)

        expected, uninterrupted = study.run(
            max_evaluations=32, initial_state=state, stop_at_checkpoint_boundary=True
        )
        actual, resumed = study.run(
            max_evaluations=32, initial_state=restored, stop_at_checkpoint_boundary=True
        )

        assert expected.records
        assert actual == expected
        assert optimizer.state_to_dict(resumed) == optimizer.state_to_dict(
            uninterrupted
        )

    @pytest.mark.parametrize("schedule_on_profile", [False, True])
    def test_from_space_defaults_runs_supplied_schedule_for_nested_permutation(
        self,
        schedule_on_profile: bool,
    ) -> None:
        space = TupleSpace(RealSpace(0.0, 1.0), PermutationSpace(size=5))
        schedule = CSAPerturbationSchedule[WeightedOrderCandidate](
            mutation_family=(CSAPerturbationSpec(NestedOrderSwap(), count=3),),
        )
        optimizer = CSAOptimizer.from_space_defaults(
            space=space,
            bank_capacity=6,
            profile=(
                CSAProfile(perturbation_schedule=schedule)
                if schedule_on_profile
                else None
            ),
            perturbation_schedule=None if schedule_on_profile else schedule,
            random_state=0,
        )
        study = Study(
            problem=Problem(space=space, objective=WeightedOrderObjective()),
            run_method=optimizer,
            evaluator=SequentialEvaluator[
                Sequence[SpaceBoundaryValue],
                WeightedOrderCandidate,
            ](),
        )

        result, _ = study.optimize(max_evaluations=60)

        assert result.best_observation is not None
        space.validate(result.best_observation.candidate)

    def test_from_space_defaults_accepts_nested_one_position_permutation(self) -> None:
        space = TupleSpace(RealSpace(0.0, 1.0), PermutationSpace(size=1))
        optimizer = CSAOptimizer.from_space_defaults(
            space=space,
            bank_capacity=6,
            random_state=0,
        )
        study = Study(
            problem=Problem(space=space, objective=WeightedOrderObjective()),
            run_method=optimizer,
            evaluator=SequentialEvaluator[
                Sequence[SpaceBoundaryValue],
                WeightedOrderCandidate,
            ](),
        )

        result, _ = study.optimize(max_evaluations=40)

        assert result.best_observation is not None
        assert result.best_observation.candidate[1] == (0,)

    def test_permutation_mutation_cold_start_preserves_declared_children_and_rng(
        self,
    ) -> None:
        space = PermutationSpace(size=6)
        family = derive_csa_defaults(space).perturbation_schedule.mutation_family
        proposal_state = CSAProposalState.from_policy(CSAProposalPolicy(enabled=True))
        adaptive_random_state = np.random.RandomState(37)
        fixed_random_state = np.random.RandomState(37)
        candidate = (0, 1, 2, 3, 4, 5)

        adaptive_indices = sample_mutation_family_indices(
            state=proposal_state,
            family=family,
            random_state=adaptive_random_state,
        )
        fixed_indices = tuple(
            index for index, spec in enumerate(family) for _ in range(spec.count)
        )
        adaptive_children = tuple(
            apply_variation_operator_from_validated_parents(
                operator=family[index].operator,
                validated_parent_space=space,
                parents=(candidate,),
                random_state=adaptive_random_state,
            )
            for index in adaptive_indices
        )
        fixed_children = tuple(
            apply_variation_operator_from_validated_parents(
                operator=family[index].operator,
                validated_parent_space=space,
                parents=(candidate,),
                random_state=fixed_random_state,
            )
            for index in fixed_indices
        )

        assert adaptive_indices == fixed_indices
        assert adaptive_children == fixed_children
        assert repr(adaptive_random_state.get_state()) == repr(
            fixed_random_state.get_state()
        )

    def test_csa_optimizer_can_emit_history_conditioned_local_search_contexts(
        self,
    ) -> None:
        space = TupleSpace(
            IntegerSpace(0, 5),
            IntegerSpace(0, 5),
        )
        optimizer = CSAOptimizer.from_space_defaults(
            space=space,
            bank_capacity=4,
            profile=CSAProfile(
                proposal_policy=CSAProposalPolicy(enabled=True),
            ),
            random_state=0,
        )
        proposal = Proposal(candidate=space.normalize((3, 1)), proposal_id="p-1")
        state = optimizer.create_initial_state()
        proposal_state = record_proposal_attribution(
            state.proposal_state,
            ProposalAttribution(
                proposal_id="p-1",
                mutated_leaf_paths=((1,),),
            ),
        ).record_generation_evidence(
            ProposalGenerationAdaptationEvidence(
                evidence_count=1,
                mutation_leaf_summaries=(
                    ProposalLeafAdaptationSummary(
                        path=(0,),
                        observation_count=1,
                        total_survival_efficiency=1.0,
                    ),
                ),
            ),
        )
        state = replace(state, proposal_state=proposal_state)

        contexts = optimizer.proposal_kernel_hints(state, (proposal,))

        assert contexts is not None
        assert len(contexts) == 1
        context = contexts[0]
        assert context is not None
        assert context.local_budget == 2
        assert context.prioritized_leaf_paths == ((1,), (0,))
        assert context.random_state_snapshot is not None
        assert optimizer.proposal_kernel_hints(state, (proposal,)) == contexts

    def test_disabled_csa_proposal_adaptation_emits_only_rng_hint(self) -> None:
        space = TupleSpace(
            IntegerSpace(0, 5),
            IntegerSpace(0, 5),
        )
        optimizer = CSAOptimizer.from_space_defaults(
            space=space,
            bank_capacity=4,
            profile=CSAProfile(
                proposal_policy=CSAProposalPolicy(enabled=False),
            ),
            random_state=0,
        )
        proposal = Proposal(candidate=space.normalize((3, 1)), proposal_id="p-1")
        state = optimizer.create_initial_state()

        contexts = optimizer.proposal_kernel_hints(state, (proposal,))

        assert contexts is not None
        assert len(contexts) == 1
        context = contexts[0]
        assert context is not None
        assert context.enabled
        assert context.local_budget is None
        assert context.prioritized_leaf_paths == ()
        assert context.random_state_snapshot is not None

    def test_csa_local_search_rng_hint_is_keyed_by_proposal_id(self) -> None:
        space = TupleSpace(
            IntegerSpace(0, 5),
            IntegerSpace(0, 5),
        )
        optimizer = CSAOptimizer.from_space_defaults(
            space=space,
            bank_capacity=4,
            random_state=0,
        )
        first_proposal = Proposal(candidate=space.normalize((3, 1)), proposal_id="p-1")
        second_proposal = Proposal(candidate=space.normalize((1, 3)), proposal_id="p-2")
        state = optimizer.create_initial_state()

        single_contexts = optimizer.proposal_kernel_hints(state, (first_proposal,))
        reordered_contexts = optimizer.proposal_kernel_hints(
            state,
            (second_proposal, first_proposal),
        )

        assert single_contexts is not None
        assert reordered_contexts is not None
        single_context = single_contexts[0]
        reordered_first_context = reordered_contexts[1]
        reordered_second_context = reordered_contexts[0]
        assert single_context is not None
        assert reordered_first_context is not None
        assert reordered_second_context is not None
        assert (
            reordered_first_context.random_state_snapshot
            == single_context.random_state_snapshot
        )
        assert (
            reordered_second_context.random_state_snapshot
            != single_context.random_state_snapshot
        )


class ConstantIntegerSampler(CandidateSampler[int]):
    """Test sampler that always returns one declared integer candidate."""

    value: int

    def __init__(self, value: int) -> None:
        self.value = value

    @override
    def sample(self, random_state: np.random.RandomState) -> int:
        _ = random_state
        return self.value


class AbsoluteDistance(DiversityMetric[int]):
    """Simple integer diversity metric for override tests."""

    @override
    def distance(self, left: int, right: int) -> float:
        return float(abs(left - right))


class IdentityMutation(VariationOperator[int]):
    """Unary test operator used to override the derived perturbation schedule."""

    @property
    @override
    def arity(self) -> int:
        return 1

    @override
    def apply(
        self,
        parents: Sequence[int],
        random_state: np.random.RandomState,
    ) -> int:
        _ = random_state
        return parents[0]


class NestedOrderSwap(VariationOperator[WeightedOrderCandidate]):
    """Unary test operator that swaps two positions of the nested permutation."""

    @property
    @override
    def arity(self) -> int:
        return 1

    @override
    def apply(
        self,
        parents: Sequence[WeightedOrderCandidate],
        random_state: np.random.RandomState,
    ) -> WeightedOrderCandidate:
        weight, order = parents[0]
        assert isinstance(order, tuple)

        swapped = list(order)
        first, second = random_state.choice(len(swapped), size=2, replace=False)
        swapped[first], swapped[second] = swapped[second], swapped[first]
        return (weight, tuple(swapped))
