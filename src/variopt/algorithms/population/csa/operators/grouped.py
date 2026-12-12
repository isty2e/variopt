"""CSA variation over independent leaves and whole permutation blocks."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Generic, Literal, TypeVar

import numpy as np
from typing_extensions import override

from .....generic_runtime import FrozenGenericSlotsCompat
from .....operators import VariationOperator
from .....randomness import random_state_choice_indices_without_replacement
from .....spaces import LeafPath, PermutationSpace, StructuredSearchSpace
from .....spaces.composites.adapters import require_integer_candidate
from .....spaces.leaf_independence import coupled_permutation_nodes
from .....spaces.types import SpaceCandidateValue
from ...permutation.operators import inversion_mutation, order_crossover, swap_mutation
from .editing import mutate_leaf_value, sample_exchange_count, sample_leaf_value
from .validation import require_parent_count, validate_fraction

BoundaryT = TypeVar("BoundaryT")
CandidateT = TypeVar("CandidateT", bound=SpaceCandidateValue)


@dataclass(frozen=True, slots=True)
class PermutationBlock:
    """One permutation occurrence addressed in its enclosing candidate.

    Parameters
    ----------
    space : PermutationSpace
        Domain of this ordering.
    prefix : LeafPath
        Path to the permutation node, excluding the position index.
    """

    space: PermutationSpace
    prefix: LeafPath
    paths: tuple[LeafPath, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Index the whole ordering for both extraction and replacement."""
        paths = tuple((*self.prefix, i) for i in range(self.space.size))
        object.__setattr__(self, "paths", paths)

    def read(
        self,
        root: StructuredSearchSpace[BoundaryT, CandidateT],
        parent: CandidateT,
    ) -> tuple[int, ...]:
        """Read this ordering from a validated parent.

        Parameters
        ----------
        root : StructuredSearchSpace[BoundaryT, CandidateT]
            Composite space that defines the block's paths.
        parent : CandidateT
            Canonical candidate in that space.

        Returns
        -------
        tuple[int, ...]
            Values in permutation position order.
        """
        return tuple(
            require_integer_candidate(root.leaf_value_at_validated_path(parent, path))
            for path in self.paths
        )


@dataclass(frozen=True, slots=True)
class VariationLayout(FrozenGenericSlotsCompat, Generic[BoundaryT, CandidateT]):
    """Independent edit units shared by a composite space's CSA operators.

    Parameters
    ----------
    space : StructuredSearchSpace[BoundaryT, CandidateT]
        Built-in composite with fixed topology and coupled permutation positions.
    """

    space: StructuredSearchSpace[BoundaryT, CandidateT]
    units: tuple[LeafPath | PermutationBlock, ...] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Collapse positions at the first leaf of each permutation in path order."""
        blocks = dict(coupled_permutation_nodes(self.space))
        units: list[LeafPath | PermutationBlock] = []
        for path in self.space.leaf_paths():
            prefix = path[:-1]
            permutation = blocks.get(prefix)
            if permutation is None:
                units.append(path)
            elif path[-1] == 0:
                units.append(PermutationBlock(permutation, prefix))
        object.__setattr__(self, "units", tuple(units))


@dataclass(frozen=True, slots=True)
class GroupedVariation(
    FrozenGenericSlotsCompat,
    VariationOperator[CandidateT],
    Generic[BoundaryT, CandidateT],
):
    """Vary a subset of independent units in a space with nested permutations.

    Parameters
    ----------
    layout : VariationLayout[BoundaryT, CandidateT]
        Independent units in the parent and child space.
    mode : {"uniform-order", "bounded-inversion", "reset-swap"}
        Paired rules for scalar leaves and permutations, respectively.
    max_fraction : float
        Fraction used to sample the number of units and as the amplitude
        parameter of the selected bounded or permutation operation.
    """

    layout: VariationLayout[BoundaryT, CandidateT]
    mode: Literal["uniform-order", "bounded-inversion", "reset-swap"]
    max_fraction: float

    def __post_init__(self) -> None:
        """Check the paired edit rule and its fractional cap."""
        validate_fraction(self.max_fraction, name="max_fraction")
        if self.mode not in ("uniform-order", "bounded-inversion", "reset-swap"):
            raise ValueError("unknown grouped variation mode")

    @property
    @override
    def arity(self) -> int:
        """Return two parents for crossover and one for mutation."""
        return 2 if self.mode == "uniform-order" else 1

    @override
    def apply(
        self,
        parents: Sequence[CandidateT],
        random_state: np.random.RandomState,
    ) -> CandidateT:
        """Apply all selected changes in one replacement on the primary parent.

        Parameters
        ----------
        parents : Sequence[CandidateT]
            Primary parent followed by the partner for crossover.
        random_state : np.random.RandomState
            Stream for unit selection and the edits in selection order.

        Returns
        -------
        CandidateT
            Canonical child with every permutation preserved as an ordering.

        Raises
        ------
        ValueError
            If the number of parents is wrong or a parent is outside the domain.
        TypeError
            If a parent is not canonical.
        """
        require_parent_count(parents, arity=self.arity)
        space = self.layout.space
        for parent in parents:
            space.validate(parent)

        units = self.layout.units
        # Wrapping a single permutation must not advance its operator's stream.
        indices: tuple[int, ...] = (0,)
        if len(units) > 1:
            count = sample_exchange_count(
                leaf_count=len(units),
                max_exchange_fraction=self.max_fraction,
                random_state=random_state,
            )
            indices = random_state_choice_indices_without_replacement(
                random_state, len(units), count
            )

        replacements: dict[LeafPath, SpaceCandidateValue] = {}
        for index in indices:
            unit = units[index]
            if isinstance(unit, PermutationBlock):
                values = self._vary_permutation(unit, parents, random_state)
                replacements.update(zip(unit.paths, values, strict=True))
            elif self.mode == "uniform-order":
                replacements[unit] = space.leaf_value_at_validated_path(
                    parents[1], unit
                )
            elif self.mode == "bounded-inversion":
                replacements[unit] = mutate_leaf_value(
                    space=space.leaf_space_at_path(unit),
                    value=space.leaf_value_at_validated_path(parents[0], unit),
                    max_perturbation_fraction=self.max_fraction,
                    random_state=random_state,
                )
            else:
                replacements[unit] = sample_leaf_value(
                    space.leaf_space_at_path(unit), random_state
                )

        return space.replace_leaf_values_in_validated_candidate(
            parents[0], replacements
        )

    def _vary_permutation(
        self,
        block: PermutationBlock,
        parents: Sequence[CandidateT],
        random_state: np.random.RandomState,
    ) -> tuple[int, ...]:
        primary = block.read(self.layout.space, parents[0])
        if self.mode == "uniform-order":
            return order_crossover(
                space=block.space,
                primary_parent=primary,
                partner_parent=block.read(self.layout.space, parents[1]),
                max_segment_fraction=self.max_fraction,
                random_state=random_state,
            )
        if self.mode == "bounded-inversion":
            return inversion_mutation(
                space=block.space,
                candidate=primary,
                max_inversion_fraction=self.max_fraction,
                random_state=random_state,
            )
        return swap_mutation(
            space=block.space,
            candidate=primary,
            max_swap_fraction=self.max_fraction,
            random_state=random_state,
        )
