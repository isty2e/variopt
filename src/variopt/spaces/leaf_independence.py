"""Detection of structured leaves that cannot change independently."""

from collections.abc import Iterator
from typing import TypeVar

from .base import SearchSpace
from .composites.adapters import CompositeChildSpace
from .composites.array_space import ArraySpace
from .composites.record_space import RecordSpace
from .composites.tuple_space import TupleSpace
from .permutation import PermutationSpace
from .structured import LeafPath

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
    return next(coupled_permutation_nodes(space), None) is not None


def coupled_permutation_nodes(
    space: SearchSpace[BoundaryT, CandidateT] | CompositeChildSpace,
) -> Iterator[tuple[LeafPath, PermutationSpace]]:
    """Locate each independently addressable, multi-position permutation.

    Parameters
    ----------
    space : SearchSpace[BoundaryT, CandidateT] | CompositeChildSpace
        Root of a built-in composite tree or a permutation itself.

    Yields
    ------
    tuple[LeafPath, PermutationSpace]
        Path prefix and space for one occurrence. Array elements have distinct
        prefixes even though they share a space.
    """
    if isinstance(space, PermutationSpace):
        if space.size > 1:
            yield (), space
    elif isinstance(space, RecordSpace):
        for name, child in space.fields:
            for path, permutation in coupled_permutation_nodes(child):
                yield (name, *path), permutation
    elif isinstance(space, TupleSpace):
        for index, child in enumerate(space.child_spaces):
            for path, permutation in coupled_permutation_nodes(child):
                yield (index, *path), permutation
    elif isinstance(space, ArraySpace):
        for path, permutation in coupled_permutation_nodes(space.element_space):
            for index in range(space.length):
                yield (index, *path), permutation
