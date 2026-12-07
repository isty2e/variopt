"""Detection of structured leaves that cannot change independently."""

from typing import TypeVar

from .base import SearchSpace
from .composites.adapters import CompositeChildSpace
from .composites.array_space import ArraySpace
from .composites.record_space import RecordSpace
from .composites.tuple_space import TupleSpace
from .permutation import PermutationSpace

BoundaryT = TypeVar("BoundaryT")
CandidateT = TypeVar("CandidateT")


def has_coupled_permutation_positions(
    space: SearchSpace[BoundaryT, CandidateT] | CompositeChildSpace,
) -> bool:
    """Return whether a space exposes permutation positions that cannot change alone.

    A ``PermutationSpace`` reports each position as an integer leaf, but a
    candidate stays valid only when positions change together. Consumers that
    replace one leaf at a time use this to reject such spaces before a run.
    A one-position permutation has a single fixed value and is not reported.
    Only the built-in composite spaces are traversed, so a custom structured
    space that wraps a ``PermutationSpace`` is not detected.

    Parameters
    ----------
    space : SearchSpace[BoundaryT, CandidateT] | CompositeChildSpace
        Space to inspect, including its nested child spaces.

    Returns
    -------
    bool
        ``True`` when ``space`` is or contains a ``PermutationSpace`` with more
        than one position.
    """
    if isinstance(space, PermutationSpace):
        return space.size > 1

    if isinstance(space, RecordSpace):
        return any(
            has_coupled_permutation_positions(child_space)
            for _field_name, child_space in space.fields
        )

    if isinstance(space, TupleSpace):
        return any(
            has_coupled_permutation_positions(child_space)
            for child_space in space.child_spaces
        )

    if isinstance(space, ArraySpace):
        return has_coupled_permutation_positions(space.element_space)

    return False
