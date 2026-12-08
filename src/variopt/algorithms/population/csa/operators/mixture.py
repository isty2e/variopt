"""Weighted operator-family wrapper for CSA perturbation schedules."""

from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import accumulate
from math import isfinite, nextafter
from typing import Generic

import numpy as np
from typing_extensions import Self, override

from variopt.generic_runtime import (
    FrozenGenericSlotsCompat,
    install_frozen_generic_slots_pickle,
)

from .....operators import VariationOperator
from .....typevars import CandidateT
from .validation import require_parent_count


@dataclass(frozen=True, slots=True)
class _WeightIntervals:
    """Compiled closed upper bounds for the positive-weight operators."""

    operator_indices: tuple[int, ...]
    upper_bounds: tuple[float, ...]

    @classmethod
    def compile(cls, weights: tuple[float, ...]) -> Self:
        active = tuple(
            (index, weight.as_integer_ratio())
            for index, weight in enumerate(weights)
            if weight > 0.0
        )
        # Every finite float is dyadic, so the largest denominator clears all
        # denominators without rounding the relative weights.
        scale = max(denominator for _, (_, denominator) in active)
        cumulative = tuple(
            accumulate(
                numerator * (scale // denominator)
                for _, (numerator, denominator) in active
            )
        )
        total = cumulative[-1]

        upper_bounds: list[float] = []
        for mass in cumulative:
            bound = mass / total
            numerator, denominator = bound.as_integer_ratio()
            # Rounding down preserves the exact closed-bound test for float draws.
            if numerator * total > mass * denominator:
                bound = nextafter(bound, 0.0)
            upper_bounds.append(bound)

        return cls(
            operator_indices=tuple(index for index, _ in active),
            upper_bounds=tuple(upper_bounds),
        )

    def operator_index(self, draw: float) -> int:
        return self.operator_indices[bisect_left(self.upper_bounds, draw)]


@dataclass(frozen=True, slots=True)
class MixtureVariation(
    FrozenGenericSlotsCompat,
    VariationOperator[CandidateT],
    Generic[CandidateT],
):
    """Choose one operator from a weighted family and apply it.

    Parameters
    ----------
    operators : Sequence[VariationOperator[CandidateT]]
        Operator family to sample from.
    weights : Sequence[float] | None, optional
        Finite, non-negative weights aligned with ``operators``, with at least
        one positive entry. When omitted, the family is sampled uniformly.

    Notes
    -----
    Zero-weight operators are not sampled. A draw on an exact cumulative
    boundary selects the earlier positive-weight operator.
    """

    operators: tuple[VariationOperator[CandidateT], ...]
    weights: tuple[float, ...]
    _weight_intervals: _WeightIntervals = field(init=False, repr=False, compare=False)

    def __init__(
        self,
        operators: Sequence[VariationOperator[CandidateT]],
        weights: Sequence[float] | None = None,
    ) -> None:
        if len(operators) == 0:
            msg = "operators must not be empty"
            raise ValueError(msg)

        operator_tuple = tuple(operators)
        if weights is None:
            weight_tuple = tuple(1.0 for _ in operator_tuple)
        else:
            weight_tuple = tuple(float(weight) for weight in weights)

        if len(weight_tuple) != len(operator_tuple):
            msg = "weights must match operators in length"
            raise ValueError(msg)

        if any(weight < 0.0 for weight in weight_tuple):
            msg = "weights must be non-negative"
            raise ValueError(msg)

        if any(not isfinite(weight) for weight in weight_tuple):
            msg = "weights must be finite"
            raise ValueError(msg)

        if all(weight == 0.0 for weight in weight_tuple):
            msg = "weights must contain at least one positive value"
            raise ValueError(msg)

        intervals = _WeightIntervals.compile(weight_tuple)
        object.__setattr__(self, "operators", operator_tuple)
        object.__setattr__(self, "weights", weight_tuple)
        object.__setattr__(self, "_weight_intervals", intervals)

    @property
    @override
    def arity(self) -> int:
        """Return the maximum arity required by the operator family."""
        return max(operator.arity for operator in self.operators)

    @override
    def apply(
        self,
        parents: Sequence[CandidateT],
        random_state: np.random.RandomState,
    ) -> CandidateT:
        """Sample one operator and produce its child.

        Parameters
        ----------
        parents : Sequence[CandidateT]
            Parent tuple large enough for the highest-arity operator in the
            family.
        random_state : np.random.RandomState
            Random state used for weighted operator selection.

        Returns
        -------
        CandidateT
            Child candidate produced by the sampled operator.
        """
        require_parent_count(parents, arity=self.arity)
        draw = float(random_state.random_sample())
        operator_index = self._weight_intervals.operator_index(draw)
        operator = self.operators[operator_index]
        return operator.apply(parents[: operator.arity], random_state)


install_frozen_generic_slots_pickle(MixtureVariation)
